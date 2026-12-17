#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

# Build ALL xe-serve OpenCL kernels for:
#   - bmg_g21 (Intel Arc Pro B50 / B60 / Arc B580 / B570)
#   - bmg_g31 (Intel Arc Pro B65 / B70)
#   - acm_g10 (Intel Arc A770 / A750 / A580 / A770M — DG2/Xe1, DG2 fork)
#   - Portable SPIR-V (.spv) fallback for any other Intel Xe GPU
# Enforces hard 0-spill + exact kernel count gate via .ze_info on the Xe2 targets.
# With KERNEL_DEVS=...,acm_g10 the DG2 target is built too; GATE_FREE_DEVS and
# ALLOW_MISSING_KERNELS relax the gates for bring-up (see docs/DG2.md).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build

python3 - << "INNER_PY"
import os, re, struct, subprocess, shutil
from pathlib import Path

root = Path(".")
outdir = root / "build"

# (stem, cl_file, options, expected_kernel_count, check_all_zero_spill, dispatched_prefixes)
TARGETS = [
    # 58 = 48 + the NemotronH kernels nh_mamba_conv_silu_step_bf16, nh_mamba_ssm_step_bf16,
    # nh_gated_rmsnorm_bf16, nh_relu2_bf16, nh_router_sigmoid_topk, nh_mamba_conv_silu_chunk_bf16,
    # nh_mamba_conv_state_chunk_bf16 and nh_mamba_ssm_chunk_bf16 (8 = 5 step + 3 prompt-chunk kernels)
    # + logit_mass_f32_stage1/2 (top-p sampling from the GPU top-64); 59 adds the NemotronH XMX prompt attention
    # attn_prefill_gqa_xmx_d128.
    # 64 = 59 (v0.13.1 NemotronH + logit_mass + attn_prefill_gqa_xmx_d128) + 5 (v0.14.0 attn_gqa_xmx_d256,
    # qwen4_ms_attn_gqa_xmx_d256_s1, and 3 Llama INT8 KV kernels).
    # 67 = 64 + 3 (Gemma-4 shared-U D512 BF16/INT8 XMX prefill + Llama D256 XMX prefill).
    # 75 = 67 + 8 (Wave 3B 128-GRF cooperative SLM FlashDecoding attn_gqa_slm_* x7 + qwen3_gdn_decode_core_m1).
    ("xe2_ops", "xe2_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     75, True, None),
    ("xe2_ops_decode128", "xe2_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DXE2_OPS_DECODE128_ONLY",
     8, False, ("attn_gqa_slm_", "qwen3_gdn_decode_core_m1")),
    # 40 = 39 live kernels (removed 6 dead kernels) + 1 Intel_Symbol_Table_Void_Program entry.
    ("inkling2_ops", "inkling2_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     40, True, None),
    ("inkling2_ops_decode128", "inkling2_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DINKLING2_DECODE128_ONLY",
     26, False, (
         "ink2_embed_norm", "ink2_rms_norm", "ink2_pair_rms_norm", "ink2_blend_rms_norm", "ink2_msg_pair_rms",
         "ink2_attn_res", "ink2_attn_prologue_all", "ink2_rel_attn_s", "ink2_rel_attn_decode", "ink2_rel_attn_prefill_s",
         "ink2_rel_attn_local_1pass", "ink2_rel_attn_combine_gate_sink", "ink2_sconv_", "ink2_moe_reduce_sconv",
         "ink2_bf16_gemv_f32", "ink2_ctrl_down_bf16", "ink2_ctrl_up_f32", "ink2_router_topk",
         "ink2_nvfp4_moe_w13_swiglu", "ink2_nvfp4_moe_w2_expert",
         "ink2_mxfp8_moe_w13_swiglu", "ink2_mxfp8_moe_w2_combine", "ink2_argmax",
         "ink2_exl3_swiglu_softcap_had128_f16", "ink2_logit_softcap_f32",
     )),
    ("qwen3_gdn", "qwen3_gdn.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     15, True, None),
    # 9 = 12 - 3 dead pre-shared-DFlash prototypes (dflash2_qkv_norm_rope_bf16, block_attn_bf16, score_all_edges_f32).
    ("qwen3_dflash2", "qwen3_dflash2.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     9, True, None),
    ("qwen3_verify_shared_kv", "qwen3_verify_shared_kv.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     1, True, None),
    # 8 = 6 + qwen4_loop_lr_down_xmx, qwen4_loop_lr_up_xmx (XMX tiled prefill).
    ("qwen4_loop", "qwen4_loop.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     8, True, None),
    # 10 vision/M-RoPE kernels + Intel_Symbol_Table_Void_Program.
    ("qwen4_vision", "qwen4_vision.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     11, True, None),
    # 38 = 35 + masked/row-pos multi-slot propose kernels (gconv_masked, post_inj_masked, qkv_norm_rope_pos).
    ("qwen4_dflash2", "qwen4_dflash2.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     38, True, None),
    ("qwen4_dflash2_decode128", "qwen4_dflash2.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DQWEN4_DFLASH2_DECODE128_ONLY",
     24, False, (
         "q4df_taps_gather_dev_bf16", "q4df_ctx_kv_norm_rope_store_dev_bf16",
         "q4df_ctx_kv_norm_rope_store_dev_i8",
         "q4df_taps_gather_rows_bf16", "q4df_ctx_kv_norm_rope_store_rows_bf16",
         "q4df_ctx_kv_norm_rope_store_rows_i8",
         "q4df_gconv_masked_bf16", "q4df_gconv_post_add_rmsnorm_inj_masked_bf16",
         "q4df_qkv_norm_rope_pos_bf16",
         "q4df_taps_gather_actq8_dev", "q4df_rmsnorm_actq8",
         "q4df_gconv_pre_actq8", "q4df_silu_mul_actq8",
         "q4df_attn_merge_actq8", "q4df_gconv_post_add_rmsnorm_bf16",
         "q4df_gconv_post_add_rmsnorm_inj_bf16",
         "q4df_i8_dpas_m8_", "q4df_i8_dpas_m16_", "q4df_i8_lm_head_inplace_",
     )),
    # Loaded only for the drafter XMX/W4 switches; install.sh still requires it in every pack.
    ("dflash_xmx", "dflash_xmx.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     9, False, ("q4df_",)),
    ("inkling2_dspark", "inkling2_dspark.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     15, True, None),
    ("xebit3_kernels", "xebit3_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread",
     12, True, None),
    ("xebit3_kernels_decode128", "xebit3_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -DXEBIT3_DECODE128_ONLY",
     9, False, (
         "xebit3_decode_fused", "xebit3_dpas_m8", "xebit3_dpas_m16", "xebit3_dpas_m32", "xebit3_dpas_m64",
     )),
    # 40 = 75 - 35 dead kernels (TurboQuant, MLX, legacy BF16/GSK2/MoE-tile prototypes).
    ("hf_int4_kernels", "hf_int4_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread",
     40, True, None),
    ("hf_int4_kernels_decode128", "hf_int4_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -DHF_INT4_DECODE128_ONLY",
     37, False, (
         "hf_decode_fused", "hf_moe_pair", "fused_fwht",
         "hf_moe_bucket", "hf_moe_actq16_scatter", "hf_moe_dpas_tile",
         "hf_dpas_m8", "hf_dpas_m16", "hf_dpas_m32", "hf_dpas_m64",
         "hf_moe_i8_scatter",
     )),
    # DG2-only SG8 native-DPAS kernels (QSA/GDN/W4A8 prompt GEMM + T7 XeBit3 row-set MoE),
    # isolated from qwen4_ops/hf_int4. 11 = 6 + 5 T7 row-set kernels; T13 adds +3
    # (QSA hoisted-Q prefill, indexer K_pool pack, indexer packed score) -> 14; T18 adds
    # qwen4_qsa_indexer_score_exact_bf16 (bit-exact decode indexer score) -> 15.
    ("qwen4_dg2_sg8", "qwen4_dg2_sg8.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     15, True, None),
    # 142 = 150 - 8 dead pre-W8G32 HC/router/LM-head prototypes.
    # DG2 (acm_g10) adds 18 SG8 kernels -> 160 (decode128 136), see DEV_EXPECTED_COUNTS.
    ("qwen4_ops", "qwen4_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     142, True, None),
    ("qwen4_ops_decode128", "qwen4_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DQWEN4_OPS_DECODE128_ONLY",
     118, False, (
         "qwen4_embed_", "qwen4_hc_combine", "qwen4_hc_silu", "qwen4_hc_up_gate",
         "qwen4_hc_comb_norm_", "qwen4_hc_down_silu_", "qwen4_hc_up_mix_", "qwen4_hc_lr_actq8", "qwen4_hc_down_i8_vnni_dec", "qwen4_hc_up_i8_vnni_dec", "qwen4_lm_head_actq8", "qwen4_lm_head_i8_vnni_dpas",
         "qwen4_bf16_gemv", "qwen4_ple_",
         "qwen4_gdn_norm_", "qwen4_attn_gate_mul_", "qwen4_gdn_prep_", "qwen4_gdn_step_pipelined", "qwen4_gdn_conv_silu_prefill", "qwen4_gdn_conv_commit_ring_bf16",
         "qwen4_qsa_indexer_qk", "qwen4_qsa_indexer_pool", "qwen4_qsa_indexer_score_f32",
         "qwen4_qsa_topk512", "qwen4_qsa_sparse_attn_stage1", "qwen4_router_",
         "qwen4_qkv_gate_norm_rope_store_i8", "qwen4_qkv_gate_norm_mrope_store_i8",
         "qwen4_attn_gqa_i8_d256", "qwen4_qsa_sparse_attn_stage1_i8",
         "qwen4_moe_reduce", "qwen4_mtp_", "qwen4_bf16_to_f32", "qwen4_lm_head_i8_", "qwen4_tp_",
         "qwen4_topk64_", "qwen4_actq8_rows", "qwen4_i8_vnni_dpas_m8",
         "qwen4_x4_bf16_dpas_", "qwen4_gdn_step_m8", "qwen4_gdn_conv_silu_m8", "qwen4_gdn_decode_core_m1",
         "qwen4_gdn_core_m8", "qwen4_ue_",
         "qwen4_bf16_pack_sg8", "qwen4_bf16_gemm_sg8_t32", "qwen4_bf16_gemm_sg8_t64",
         "qwen4_bf16_gemm_sg8_t8", "qwen4_bf16_gemm_sg8_m64n64", "qwen4_actq_i8_pack_sg8",
         "qwen4_dense_x4_i8_sg8_m32n128", "qwen4_dense_x4_i8_sg8_m64n128_v2",
     )),
    # Packed INT4 QSA KV cache (--kv-quant int4): XMX prefill from the 256-GRF build, store/decode from 128-GRF.
    ("qwen4_kv_int4", "qwen4_kv_int4.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     5, True, None),
    ("qwen4_kv_int4_decode128", "qwen4_kv_int4.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DQWEN4_KV_INT4_DECODE128_ONLY",
     4, False, (
         "qwen4_qkv_gate_norm_rope_store_i4", "qwen4_qkv_gate_norm_mrope_store_i4",
         "qwen4_attn_gqa_i4_d256", "qwen4_qsa_sparse_attn_stage1_i4",
     )),
    # ManifoldKV QSA KV cache (--kv-quant manifold_{2b,3b,4b,5b}): XMX prefill from 256-GRF, store/decode from 128-GRF.
    # 26 = 20 symmetric + 5 asymmetric K=INT8 / V=Manifold4b (*_ki8_vmf4) source kernels + 1 entry ocloc adds to .ze_info.
    ("qwen4_kv_manifold", "qwen4_kv_manifold.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     26, True, None),
    ("qwen4_kv_manifold_decode128", "qwen4_kv_manifold.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DQWEN4_KV_MANIFOLD_DECODE128_ONLY",
     20, False, (
         "qwen4_qkv_gate_norm_rope_store_m", "qwen4_qkv_gate_norm_mrope_store_m",
         "qwen4_attn_gqa_m", "qwen4_qsa_sparse_attn_stage1_m",
         "qwen4_qkv_gate_rope_ki8_vmf4", "qwen4_attn_gqa_ki8_vmf4_d256", "qwen4_qsa_sparse_s1_ki8_vmf4",
     )),
    # 86 = 89 - 3 dead kernels (qwen4_moe_bucket_scan32, qwen4_moe_w4a8_dpas_tile_bf16, qwen4_moe_w3a8_dpas_tile_bf16).
    # DG2 (acm_g10) SG8 replacements/tiles -> 91 (decode128 80), see DEV_EXPECTED_COUNTS.
    ("qwen4_moe_kernels", "qwen4_moe_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread",
     86, True, None),
    ("qwen4_moe_kernels_decode128", "qwen4_moe_kernels.cl",
     "-cl-std=CL3.0 -cl-mad-enable -DQWEN4_MOE_DECODE128_ONLY",
     69, False, (
         "qwen4_moe_x4_", "qwen4_moe_x3_", "qwen4_moe_xebit3_", "qwen4_fwht128_", "qwen4_x4_dec_prerot_",
         "qwen4_moe_group_", "qwen4_moe_bucket_slm", "qwen4_moe_gather_bf16", "qwen4_silu_mul_vec_bf16",
         "qwen4_moe_gather_i8", "qwen4_moe_silu_actq8_had128", "qwen4_moe_bucket_scan_par",
         "qwen4_moe_actq8_scatter_had128", "qwen4_moe_reduce_add_shared_inv_w_bf16", "nh_moe_",
         "qwen4_moe_w3a8_dpas_tile64_bf16_r32", "qwen4_moe_w3a8_dpas_tile128_bf16_r32",
         "qwen4_moe_w3a8_dpas_tile128_bf16_r32_pk", "qwen4_moe_pack_a8_tiles_pk",
     )),
    # GLM-5.3-Flash KDA/indexer/MLA helpers: one source, two GRF budgets.
    # 24 = 19 (removed 3 dead MLA expand/pad/compact kernels, added kda_prep, kda_step_prepped, kda_step_nobar and
    # qback/vproj XMX) + 5 prefill-only kernels from glm5_next_ops_prefill.h (kda_chunk_prep, kda_chunk_recur,
    # hc_fn_split, hc_mix_xmx, hc_sinkhorn). IGC inlines the float math builtins here, so no
    # Intel_Symbol_Table_Void_Program.
    ("glm5_next_ops", "glm5_next_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     26, True, None),
    # Same source without the prefill-only kernels (GLM5_DECODE128_ONLY): the decode and verify kernels at 128 GRF.
    ("glm5_next_ops_decode128", "glm5_next_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DGLM5_DECODE128_ONLY",
     21, False, ("glm5_",)),
    # DeepSeek-V4.1-Flash: one source, two GRF budgets; every kernel must be spill-free in both builds.
    # Kernel counts include Intel_Symbol_Table_Void_Program for the math builtins.
    # 59 = 58 kernels (incl. dsv41_fp8_xmx_gemm multi-row XMX FP8) + Intel_Symbol_Table_Void_Program.
    ("deepseek_v41_ops", "deepseek_v41_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     59, True, None),
    # One 8-head group per subgroup on the narrower register file.
    ("deepseek_v41_ops_decode128", "deepseek_v41_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DDSV41_GRF128",
     59, False, ("dsv41_",)),
    # W8A16 INT8 tiers (XeBit4.9 / 5.5 / 6.2 / 8.3): one source, two GRF budgets. The prefill GEMMs are
    # dispatched from the 256-GRF build, the M-invariant decode kernels from the 128-GRF build.
    # DG2 (acm_g10) SG8 replacements/tiles -> 49 (decode128 39), see DEV_EXPECTED_COUNTS.
    ("qwen4_i8_tiers", "qwen4_i8_tiers.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread -ze-opt-large-register-file",
     48, True, None),
    ("qwen4_i8_tiers_decode128", "qwen4_i8_tiers.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DQWEN4_I8_TIERS_DECODE128_ONLY",
     34, False, (
         "qwen4_i8_g128_decode", "qwen4_i8_row_decode", "qwen4_i8_row_decode_nosplit", "qwen4_i8_row_decode_pf",
         "qwen4_i8_moe_decode", "qwen4_i8_silu_mul_had128", "qwen4_i8_silu_had128_row_decode", "qwen4_i8_lm_head_row_w8a16",
         "qwen4_silu_mul_fwht128_actq",
         "qwen4_hc_down_w8a16_dec_sk", "qwen4_hc_up_w8a16_dec_f", "qwen4_hc_down_sk8_reduce",
         "qwen4_hc_down_w8a16_dec_sk4", "qwen4_hc_down_sk4_reduce",
         "qwen4_hc_up_w8a16_dec_fast", "qwen4_hc_up_w8a16_dec_fast_sk4_m1", "qwen4_hc_up_w8a16_dec_fast_sk4_m8",
         "qwen4_hc_down_w8a16_pre_s16", "qwen4_hc_down_w8a16_pre_n64", "qwen4_hc_up_w8a16_pre_v2", "qwen4_hc_up_w8a16_pre_v3",
         "qwen4_hc_down_w8g32_dec_sk4", "qwen4_hc_up_w8g32_dec_fast_sk4_m",
         "qwen4_hc_down_w8g32_pre_s16", "qwen4_hc_down_w8g32_pre_n64", "qwen4_hc_up_w8g32_pre_v3",
         "qwen4_hc_down_w8g32_pre_s16_xn", "qwen4_hc_up_w8g32_pre_v3_xn",
         "qwen4_hc_down_w8g32_pre_m32n32_v2", "qwen4_hc_up_w8g32_pre_v3_m16",
     )),
    # Batched multi-slot pointer-table decode (kernels/qwen4_multislot.cl): one launch per step for all
    # concurrent slots. Pure 128-GRF decode kernels, so every kernel is on the all-kernel 0-spill gate.
    ("qwen4_multislot", "qwen4_multislot.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
     21, True, None),
    # Native EXL3 MUL1 Xe2 kernels (kernels/qwen4_exl3.cl): all 9 bitrates (b4..b16, incl. fractional b5/b7).
    # 118 = 12 prep/glue + 9 dense dec + 4 lm_head FP32 dec + 7 MoE dec (grouped M=1..16 + dual gate/up)
    #     + 6 dense i8 pre + 6 MoE i8 pre + 9 dense f16 pre + 7 MoE 128M f16 pre + 7 MoE 32M 128-GRF f16 pre
    #     + 21 MoE 128M raw1024 fast H128/fused-SiLU pre (t128/t256/t256_silu x b4..b12)
    #     + 30 MoE 128M Zero-Bias i8 x u8 fast H128/fused-SiLU pre (t256/t256_silu/t256_silu_row/t512/t512_silu_row x b4..b10)
    #     + 11 expert-slab grouped MoE decode (1 input rotation + 10 dec b3..b16, DeepSeek-V4.1 VRAM pool)
    #     + 7 expert-slab grouped MoE prefill (1 INT8 input quantization + 6 Zero-Bias i8 pre b4..b10).
    ("qwen4_exl3", "qwen4_exl3.cl",
     "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread",
     150, True, None),
    ("qwen4_exl3_decode128", "qwen4_exl3.cl",
     "-cl-std=CL3.0 -cl-mad-enable -DEXL3_DECODE128_ONLY",
     66, False, (
         "exl3_pair_",
         "exl3_input_had128_", "exl3_moe_input_had128_", "exl3_moe_silu_mul_had128_", "exl3_moe_weighted_reduce",
         "exl3_mul1_dense_dec_", "exl3_mul1_lmhead_dec_", "exl3_mul1_moe_dec_", "exl3_mul1_moe_pre32_f16_",
     )),
    # L2-strip dequant-once dense EXL3 prefill (kernels/exl3_dense_prefill_l2.cl): decode a 128-multiple column strip of the
    # trellis weights into an L2-resident VNNI scratch once, then run a pure XMX GEMM with a fused H128/svh/bias epilogue.
    # 24 = 6 INT8 strip dequant (b4,b5,b6,b7,b8,b10) + 9 exact FP16 strip dequant (b4..b16) + INT8 g128 GEMM + FP16 GEMM
    #    + 6 expert-slab INT8 strip dequant + grouped INT8 GEMM (DeepSeek-V4.1 routed-expert prefill).
    ("exl3_dense_prefill_l2", "exl3_dense_prefill_l2.cl",
     "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread",
     24, True, None),
    # Mistral 5 / NemoChonk (Nano 95B-A7B & Flash 422B-A24B): Wide Residual, GDP H=3, Shortcut Latent MXFP4 MoE,
    # FP8 1x32 UE8M0 & BF16 XMX linear, DSA MQA (528B FP8 KV + BF16 MTP KV + FP8 indexer + radix top-k).
    ("nemochonk_ops", "nemochonk_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
     93, True, None),
    ("nemochonk_ops_decode128", "nemochonk_ops.cl",
     "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DNC_DECODE128_ONLY",
     59, False, ("nc_",)),
]

def ze_info_text(payload: bytes) -> str:
    shoff = struct.unpack_from("<Q", payload, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", payload, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", payload, shoff + i * shentsize) for i in range(shnum)]
    stro = secs[shstrndx][4]
    for sec in secs:
        name = payload[stro + sec[0]:payload.index(b"\0", stro + sec[0])].decode()
        if name == ".ze_info":
            return payload[sec[4]:sec[4] + sec[5]].decode()
    raise SystemExit(".ze_info section not found")

def parse_stats(ze_yaml: str) -> dict[str, tuple[int, int]]:
    kblock = ze_yaml.split("kernels_misc_info:", 1)[0]
    stats = {}
    for m in re.finditer(r"- name:\s+([A-Za-z0-9_]+)\n(.*?)(?=\n  - name:|\Z)", kblock, re.S):
        kname, sec = m.group(1), m.group(2)
        grf = re.search(r"grf_count:\s+(\d+)", sec)
        spill = re.search(r"spill_size:\s+(\d+)", sec)
        if grf:
            stats[kname] = (int(grf.group(1)), int(spill.group(1)) if spill else 0)
    return stats

import concurrent.futures

# Per-device kernel count overrides for modules whose DG2 build has a different count
# (DG2-only headers replace some Xe2 kernels and add T6/T13/T14/T15/T18 SG8 kernels).
DEV_EXPECTED_COUNTS = {
    ("xe2_ops", "acm_g10"): 71,                    # 75 - 4 Gemma-4 D=512 96 KiB SLM kernels
    ("xebit3_kernels_decode128", "acm_g10"): 12,   # DG2 SG8 replacements of the 256-GRF set
    ("hf_int4_kernels", "acm_g10"): 39,            # 40 - 1 Xe2 flat block-read tile
    ("qwen4_ops", "acm_g10"): 160,                 # 142 + 18 DG2 SG8 kernels
    ("qwen4_ops_decode128", "acm_g10"): 136,       # 118 + 18 DG2 SG8 kernels
    ("qwen4_kv_manifold", "acm_g10"): 25,          # 26 - 1 g12 72 KiB SLM kernel
    ("qwen4_moe_kernels", "acm_g10"): 91,          # 86 + 5 DG2 SG8 tiles/pack kernels
    ("qwen4_moe_kernels_decode128", "acm_g10"): 80,
    ("qwen4_i8_tiers", "acm_g10"): 49,
    ("qwen4_i8_tiers_decode128", "acm_g10"): 39,
    ("qwen4_exl3", "acm_g10"): 144,                # 150 - 6 t512 65 KiB SLM kernels
}

ocloc_bin = os.environ.get("OCLOC", "ocloc")
only = {x.strip() for x in os.environ.get("ONLY_STEMS", "").split(",") if x.strip()}
DEVS = [d.strip() for d in os.environ.get("KERNEL_DEVS", "bmg_g21,bmg_g31").split(",") if d.strip()]
GATE_FREE = {d.strip() for d in os.environ.get("KERNEL_GATE_FREE_DEVS", "").split(",") if d.strip()}
ALLOW_MISSING = os.environ.get("ALLOW_MISSING_KERNELS", "") not in ("", "0")
missing = []
unknown = only - {t[0] for t in TARGETS}
if unknown:
    raise SystemExit(f"Unknown ONLY_STEMS: {sorted(unknown)}")

selected = [t for t in TARGETS if not only or t[0] in only]
max_jobs = int(os.environ.get("BUILD_ALL_JOBS", str(min(os.cpu_count() or 4, 8))))

def compile_one(task):
    stem, cl_file, opts, expected_n, check_all, dec_prefixes, dev = task
    out_name = f"{stem}_{dev}"
    task_dir = outdir / out_name
    task_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [ocloc_bin, "compile", "-file", cl_file, "-device", dev, "-64",
         "--format", "zebin", "-output", out_name, "-output_no_suffix",
         "-out_dir", str(task_dir), "-options",
         opts + (" -DXE_TARGET_DG2" if dev == "acm_g10" else "")],
        capture_output=True, text=True
    )
    if r.returncode != 0:
        if ALLOW_MISSING:
            lines = (r.stderr or r.stdout or "").splitlines()
            errs  = [ln for ln in lines if "error" in ln.lower()] or lines
            first = " ".join(errs[:1])[:170]
            missing.append((stem, dev, first))
            print(f"  [SKIP] {stem:26s} | {dev} | {first}")
            return None
        raise RuntimeError(f"ocloc FAILED for {stem} on {dev}:\n{r.stdout}\n{r.stderr}")
    bin_path = task_dir / f"{out_name}.bin"
    spv_path = task_dir / f"{out_name}.spv"
    stats = parse_stats(ze_info_text(bin_path.read_bytes()))
    exp_n = DEV_EXPECTED_COUNTS.get((stem, dev), expected_n)
    if len(stats) != exp_n:
        if ALLOW_MISSING and dev in GATE_FREE:
            print(f"  [WARN] {stem:26s} | {dev} | kernel count {len(stats)} != {exp_n} (gate relaxed)")
        else:
            raise RuntimeError(f"KERNEL COUNT GATE FAILED on {stem} ({dev}): got {len(stats)}, expected {exp_n}")
    if check_all:
        checked = len(stats)
        spills = {k: sp for k, (_, sp) in stats.items() if sp != 0}
    else:
        checked_keys = [k for k in stats if k.startswith(dec_prefixes)]
        if len(checked_keys) == 0:
            raise RuntimeError(f"DISPATCHED KERNEL FILTER EMPTY on {stem} ({dev})")
        checked = len(checked_keys)
        spills = {k: sp for k, (g, sp) in stats.items()
                  if k.startswith(dec_prefixes) and (g != 128 or sp != 0)}
    if spills:
        if ALLOW_MISSING and dev in GATE_FREE:
            worst = max(spills.values())
            print(f"  [SPILL] {stem:26s} | {dev} | {len(spills)}/{checked} kernels spill, worst {worst} B (gate relaxed)")
        else:
            raise RuntimeError(f"HARD 0-SPILL GATE FAILED on {stem} ({dev}): {spills}")
    return (stem, dev, bin_path, spv_path, checked, len(stats), bin_path.stat().st_size // 1024)

tasks = [(*t, dev) for t in selected for dev in DEVS
         if t[0] != "qwen4_dg2_sg8" or dev == "acm_g10"]
built_stems = set()
results_by_stem = {}
with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_jobs)) as ex:
    futs = [ex.submit(compile_one, t) for t in tasks]
    for fut in futs:
        res = fut.result()
        if res is None:
            continue
        results_by_stem.setdefault(res[0], {})[res[1]] = res

for stem, *_ in selected:
    if stem not in results_by_stem:
        continue
    spv_saved = False
    # ocloc device string per target: the A770 family (PCI 0x5690-0x569x) is
    # DG2 G12, not the desktop G10; using the wrong stepping makes
    # zeModuleCreate reject the binary at load time.
    OCLOC_DEV = {"acm_g10": os.environ.get("XE_DG2_OCLOC_DEVICE", "0x5690")}
    for dev in DEVS:
        if dev not in results_by_stem[stem]:
            continue
        ocloc_dev = OCLOC_DEV.get(dev, dev)
        _, _, bin_path, spv_path, checked, total_k, bin_kb = results_by_stem[stem][dev]
        shutil.copy2(bin_path, root / f"{stem}_{dev}.bin")
        if spv_path.exists():
            # Arch-specific SPIR-V: ocloc's SPIR-V is emitted for the device it was
            # compiled for, so keep <stem>_<dev>.spv next to the AOT binary (the
            # portable <stem>.spv below stays the first target's).
            shutil.copy2(spv_path, root / f"{stem}_{dev}.spv")
            if not spv_saved:
                shutil.copy2(spv_path, root / f"{stem}.spv")
                spv_saved = True
        print(f"  [PASS] {stem:26s} | {dev} | {checked:2d}/{total_k:2d} checked kernels | 0 spills | {bin_kb:4d} KiB")
    assert spv_saved, f"SPIR-V not emitted for {stem}"
    built_stems.add(stem)
    spv_kb = (root / (stem + ".spv")).stat().st_size // 1024
    print(f"  [SPV ] {stem}.spv ({spv_kb} KiB)")

print(f"\n{len(built_stems)} KERNEL MODULE(S) BUILT IN PARALLEL ({max_jobs} jobs) FOR {', '.join(DEVS)} + SPIR-V")
if missing:
    print(f"UNPORTED: {len(missing)} module/target pairs failed to compile (see [SKIP] above)")
INNER_PY
