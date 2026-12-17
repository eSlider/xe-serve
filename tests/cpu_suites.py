#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Single list of the GPU-free test suites, and the runner CI calls.

    python3 tests/cpu_suites.py [--group cpp,py] [--jobs 4] [--only NAME,NAME] [--list]

Every tests/test_*.cpp and tests/test_*.py must be in SUITES, in EXCLUDED (with the reason), or be named in
.github/workflows/ci.yml directly. tests/audit_static.py gate 8 enforces that, so a new suite cannot be added
and then forgotten. The runner prints the excluded suites on every run so a known failure stays visible.

Groups: cpp (C++ build + run), py (stdlib only), py-torch (needs torch, numpy, safetensors; own CI job).
Set CXX to the compiler executable for the C++ suites, HTTP mock and static audit (default: g++).
`--group all` runs every group.
"""
import argparse
import concurrent.futures as cf
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BASE_OPT = ["-O2", "-Wall", "-Wextra", "-Werror"]
GC = ["-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections"]
PTHREAD = ["-lpthread"]
CPU_ONLY = ["-DXE_SAFETENSORS_CPU_ONLY"]
TOK = ["src/tokenizer.cpp"]
STRUCT = ["src/structured_output.cpp"]
VIS = ["src/qwen4_vision.cpp"]
HTTP_SRC = TOK + VIS + STRUCT  # what tests that include src/http_server.cpp link


@dataclass(frozen=True)
class Suite:
    name: str                       # tests/<name>.cpp or tests/<name>.py
    kind: str = "cpp"               # cpp | py | py-torch
    srcs: tuple = ()                # extra sources (cpp)
    flags: tuple = ()               # extra compiler flags (cpp) or script args (py)
    opt: tuple = tuple(BASE_OPT)    # optimisation and warning flags (cpp)
    env_runs: tuple = ({},)         # one run per env dict (cpp)


def cpp(name, srcs=(), flags=(), opt=BASE_OPT, env_runs=({},)):
    return Suite(name, "cpp", tuple(srcs), tuple(flags), tuple(opt), tuple(env_runs))


def py(name, kind="py", args=()):
    return Suite(name, kind, flags=tuple(args))


SUITES = [
    # Header-only or self-contained: g++ tests/<name>.cpp
    cpp("test_addons"),
    cpp("test_bandwidth_drafting_cpu"),
    cpp("test_batched_spec_draft_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_dense_verify_exact_cpu", flags=["-ffp-contract=off"]),
    cpp("test_dflash_ext_cpu"),
    cpp("test_dspine_b16_cpu"),
    cpp("test_dflash_vocab_map_cpu"),
    cpp("test_dflash_w4_cpu"),
    cpp("test_eos_ids_cpu"),
    cpp("test_exl3_dense_prefill_cpu"),
    cpp("test_exl3_dec_sk_cpu"),
    cpp("test_ts_mbu_cpu"),
    cpp("test_gdn_bf16_sstate_cpu"),
    cpp("test_gdn_decode_core_m1_cpu", flags=["-ffp-contract=off"]),
    cpp("test_hc_comb_norm_inj_cpu", flags=["-ffp-contract=off"]),
    cpp("test_gdn_wy_recur_slm_cpu"),
    cpp("test_gemma4_exl3_cpu", flags=PTHREAD),
    cpp("test_gemma4_moe_cache_cpu", flags=PTHREAD),
    cpp("test_glm53_cpu", srcs=["src/glm5_next_model.cpp"]),
    cpp("test_glm5_ep2_cpu", srcs=["src/glm5_next_model.cpp"], flags=["-ffp-contract=off"]),
    cpp("test_glm5_cold_read_pool_cpu", flags=PTHREAD),
    cpp("test_glm5_kda_mla_xmx_cpu", flags=["-ffp-contract=off"]),
    cpp("test_glm5_kda_chunk_cpu", srcs=["src/glm5_next_model.cpp"], flags=["-ffp-contract=off"]),
    cpp("test_glm5_warroom_cpu", flags=["-ffp-contract=off"]),
    cpp("test_host_pipeline_cpu", flags=PTHREAD),
    cpp("test_hardware_doctor_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_hardware_policy_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"], flags=PTHREAD),
    cpp("test_i8_decode_pf_cpu", flags=["-ffp-contract=off", "-pthread"]),
    cpp("test_i8_tiers_and_prefix", flags=PTHREAD),
    cpp("test_interleave_policy_cpu"),
    cpp("test_kv_int4_cpu"),
    cpp("test_kv_pool_admission_cpu"),
    cpp("test_m16_single_pass_cpu"),
    cpp("test_manifold_kv_cpu"),
    cpp("test_moe_bucket_cpu"),
    cpp("test_moe_cpu_cold_cpu", flags=PTHREAD),
    cpp("test_moe_kv_lend_hot_profile_cpu", flags=PTHREAD),
    cpp("test_moe_residency_cpu"),
    cpp("test_moe_tiers_cpu", flags=["-pthread"]),
    cpp("test_moe_link_policy_cpu"),
    cpp("test_moe_tile256_epilogue_cpu", flags=["-ffp-contract=off"]),
    cpp("test_moe_w3a8_fused_gu_cpu", flags=["-ffp-contract=off"]),
    cpp("test_ngram_nvme_cpu", flags=PTHREAD),
    cpp("test_nvme_prefix_cache_cpu", flags=PTHREAD),
    cpp("test_ple_simd_cpu", opt=["-O3", "-Wall", "-Wextra", "-Werror"], flags=PTHREAD,
        env_runs=[{}, {"XE_PLE_SCALAR": "1"}]),
    cpp("test_prefill_glue_cpu", opt=["-O3", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"],
        flags=["-ffp-contract=off"]),
    cpp("test_protocols_and_agent"),
    cpp("test_q4_asymmetric_kv_cpu"),
    cpp("test_qwen3_exl3_cpu", flags=PTHREAD),
    cpp("test_queue_wait_stats", flags=PTHREAD),
    cpp("test_qwen3_hybrid_layout_cpu"),
    cpp("test_qwen3_prefill_decode_kernels_cpu"),
    cpp("test_qwen3_speculative_cpu"),
    cpp("test_qwen3_verify_cpu"),
    cpp("test_qwen38_flashnext_v014_cpu", flags=PTHREAD),
    cpp("test_qwen4_dense_mlp_cpu"),
    cpp("test_qwen4_dflash2_tp_cpu"),
    cpp("test_qwen4_exl3_cpu", flags=PTHREAD),
    cpp("test_qwen4_idx_rows_cpu"),
    cpp("test_qwen4_launch_fusion_cpu"),
    cpp("test_qwen4_layer_slice_cpu"),
    cpp("test_qwen4_live_slot_mtp_cpu"),
    cpp("test_qwen4_moe_stream_cpu"),
    cpp("test_qwen4_multislot_exactness_cpu", flags=["-ffp-contract=off"]),
    cpp("test_qwen4_ngram_geometry", flags=PTHREAD),
    cpp("test_qwen4_pd_protocol_cpu"),
    cpp("test_qwen4_pp_split_cpu"),
    cpp("test_qwen4_prefill_opt_cpu", flags=["-ffp-contract=off"]),
    cpp("test_qwen4_qsa_chunk_shape_cpu"),
    cpp("test_qwen4_qsa_score_stride_cpu"),
    cpp("test_qwen4_qsa_top512_cpu"),
    cpp("test_qwen4_spec_commit_cpu"),
    cpp("test_qwen4_swarm_scheduler_cpu"),
    cpp("test_qwen4_tp_int8_ratio_cpu"),
    cpp("test_qwen4_verify_rows_cpu"),
    cpp("test_sampler_partial_sort_cpu"),
    cpp("test_sampler_nucleus_topk_cpu"),
    cpp("test_sampler_unit"),
    cpp("test_sampling_topk_need_cpu"),
    cpp("test_spec_sampling_dist_cpu"),
    cpp("test_solospec_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_solospec_asan_cpu",
        opt=["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_glm5_spec_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_glm5_spec_asan_cpu",
        opt=["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror"]),
    cpp("test_spec_adaptive_backoff_cpu", opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"]),
    cpp("test_thinking_budget_cpu"),
    cpp("test_vram_reserve_cpu"),
    cpp("test_w3a8_unpack_cpu"),
    cpp("test_wave3_cpu"),
    cpp("test_xedraft_ar32_cpu"),
    cpp("test_xedraft_contract_cpu"),
    cpp("test_xedraft_loader_cpu"),
    cpp("test_propose_finish_pool_cpu", opt=["-O1", "-g", "-fsanitize=thread"], flags=PTHREAD),
    # Needs the tokenizer and structured-output sources.
    cpp("test_agentic_turbo_cpu", srcs=TOK + STRUCT),
    cpp("test_agentic_turbo_loop_cpu", srcs=TOK + STRUCT),
    cpp("test_gemma4_dense_cpu", srcs=TOK),
    cpp("test_reasoning_splitter_cpu", srcs=TOK),
    cpp("test_unicode_number_cpu"),
    cpp("test_structured_output", srcs=TOK + STRUCT),
    cpp("test_structured_output_cpu", srcs=TOK + STRUCT, flags=PTHREAD),
    cpp("test_structured_speculative_cpu", srcs=TOK + STRUCT),
    # Include src/http_server.cpp or link the HTTP stack.
    cpp("test_cli_serving", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_http_boundary_cpu", srcs=["src/http_server.cpp"] + HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_http_observability", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_http_pool", srcs=["src/http_server.cpp"] + HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_http_timings", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_logit_bias_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_thinking_budget_families_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_tool_call_arg_order_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_tool_call_reasoning_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_dsv41_tools_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_glm53_tools_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_tool_vision_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_inspect_and_templates", srcs=["src/checkpoint_inspect.cpp", "src/safetensors.cpp"] + HTTP_SRC,
        flags=CPU_ONLY + GC + PTHREAD),
    cpp("test_qwen3_i8_and_o11y_cpu", srcs=["src/checkpoint_inspect.cpp", "src/safetensors.cpp"] + HTTP_SRC,
        flags=CPU_ONLY + GC + PTHREAD),
    # Level Zero is fault-injected inside these tests; they link l0_runtime.cpp but never open a device.
    cpp("test_kv_pool_concurrency_cpu", srcs=["src/l0_runtime.cpp"], opt=["-O1", "-g", "-fsanitize=thread"],
        flags=GC + PTHREAD),
    cpp("test_qwen4_lora_cpu", srcs=["src/safetensors.cpp"], flags=CPU_ONLY),
    cpp("test_qwen4_vision_cpu", srcs=TOK + ["src/safetensors.cpp", "src/qwen4_vision.cpp", "src/l0_runtime.cpp"],
        flags=GC + PTHREAD),
    cpp("test_qwen4_tp_ctor", srcs=["src/qwen4_model.cpp", "src/qwen4_vision.cpp", "src/l0_runtime.cpp",
                                   "src/safetensors.cpp"],
        opt=["-O1", "-Wall", "-Wextra", "-Werror"], flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_qwen4_vision_residency_cpu"),
    cpp("test_agent_vision_residency_cpu", srcs=VIS, flags=GC + PTHREAD),
    cpp("test_thinking_close_mask_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_moe_route_order_cpu"),
    cpp("test_moe_rowset_cpu", flags=["-ffp-contract=off"]),
    cpp("test_moe_route_dump_cpu"),
    cpp("test_cli_validation_cpu", srcs=HTTP_SRC, flags=GC + PTHREAD),
    cpp("test_http_frame_sse_cpu", flags=GC + PTHREAD),
    cpp("test_ngram_header_bounds_cpu"),
    cpp("test_safetensors_header_cpu", srcs=["src/safetensors.cpp"], flags=CPU_ONLY),
    cpp("test_vision_config_cpu", srcs=VIS + TOK + ["src/safetensors.cpp", "src/l0_runtime.cpp"], flags=GC + PTHREAD),
    cpp("test_env_num_cpu"),
    cpp("test_nemotron_h_config_cpu"),
    cpp("test_nemotron_h_layout_cpu", srcs=["src/safetensors.cpp"], flags=CPU_ONLY + PTHREAD),
    cpp("test_nemotron_h_exl3_cpu", flags=CPU_ONLY + PTHREAD),
    cpp("test_nemotron_h_verify_batch_cpu", flags=PTHREAD),
    cpp("test_nemotron_h_ref_cpu"),
    cpp("test_digit_combine_exact_cpu"),
    cpp("test_kernel_spill_gate_cpu"),
    cpp("test_llama_inkling2_exl3_cpu", flags=PTHREAD),
    cpp("test_llama_decode_splits_cpu", flags=PTHREAD),
    cpp("test_llama_kv_i8_cpu"),
    cpp("test_gemma4_prefix_cache_cpu"),
    cpp("test_lineage_prefix_cache_cpu"),
    cpp("test_xe_core_cpu"),
    cpp("test_quickstart_and_mem_summary_cpu"),
    cpp("test_launcher_catalog_cpu"),
    cpp("test_launcher_server_cpu", srcs=["src/launcher_server.cpp"], flags=PTHREAD),
    cpp("test_nemotron_h_dflash_cpu"),
    cpp("test_nemotron_h_cli_cpu"),
    cpp("test_nemochonk_cpu", flags=["-ffp-contract=off"]),
    cpp("test_nemochonk_tokenizer_cpu", srcs=TOK),
    py("test_nemochonk_tokenizer"),
    cpp("test_dsv41_pp_plan",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_pp_split_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_exl3_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_yoco_prefill_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_dspark_gate_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_dspark_chain_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_warroom_memory_cpu",
        srcs=["src/deepseek_v41_model.cpp", "src/deepseek_v41_engram.cpp", "src/l0_runtime.cpp", "src/safetensors.cpp"],
        flags=GC + ["-lze_loader", "-pthread"]),
    cpp("test_dsv41_spec_hybrid_cpu"),
    cpp("test_dsv41_residency_ext_cpu", flags=PTHREAD),
    cpp("test_dsv41_cache_cpu"),
    cpp("test_dsv41_decode_residency_cpu"),
    cpp("test_exl3_cpu_cold_moe_cpu", flags=["-pthread"]),
    cpp("test_dsv41_ep2_cpu", flags=PTHREAD),
    cpp("test_dsv41_decode_wait_cpu", flags=["-ffp-contract=off"]),
    cpp("test_dsv41_moe_prefill_plan_cpu"),
    cpp("test_dsv41_woa_group_cpu"),
    cpp("test_dsv41_io_coalesce_prefetch_cpu",
        opt=["-O2", "-Wall", "-Wextra", "-Wuninitialized", "-Werror"], flags=PTHREAD),
    cpp("test_dsv41_sa_split_cpu", flags=["-ffp-contract=off"]),
    cpp("test_dsv41_hc_split_cpu", flags=["-ffp-contract=off"]),
    cpp("test_dsv41_engram_prefetch_cpu", srcs=["src/deepseek_v41_engram.cpp", "src/safetensors.cpp"],
        flags=CPU_ONLY + PTHREAD),
    cpp("test_cpu_cache_info_cpu"),
    cpp("test_l0_arg_cache_cpu"),
    # Python, standard library only.
    py("test_qwen4_flops_bytes"),  # skills/ FLOPs and weight-bytes calculator
    py("test_http_auth"),  # builds tests/http_mock_server.cpp itself; startup checks skip without build/xe-serve
    py("test_xe_census"),
    py("test_xe_exl3_allocate"),
    py("test_xe_release_bench"),
    py("test_xe_check_hf_quant"),  # offline HF quant compatibility and hardware-fit fixtures
    py("test_nemotron_h_logit_gate_cpu"),  # manifest and decision rules of the NemotronH logit gate
    py("test_dg2_t13_layout_cpu"),  # T13 DG2 prefill layouts (indexer pack, HC Xn recompute, W3A8 r32, Q hoist)
    py("test_dg2_t14_layout_cpu"),  # T14 DG2 prefill M/N-reuse layouts (dense W4A8 m32, HC down m32n32)
    py("test_dg2_t15_layout_cpu"),  # T15 DG2 prefill 128-GRF HC/dense and packed-A MoE layouts
    # Python, needs torch (CPU wheel), numpy and safetensors.
    py("test_extract_glm5_mtp_sidecar", "py-torch"),  # numpy only; runs in the job that installs numpy
    py("test_repack_gptq_sym4_g64", "py-torch"),  # numpy only; runs in the job that installs numpy
    py("test_mxfp4_census", "py-torch"),  # numpy only; runs in the job that installs numpy
    py("test_gemma4_gptq_cpu", "py-torch"),
    py("test_quantize_nemotron_h_xebit4", "py-torch"),
    py("test_quantize_gemma4_12b_cpu", "py-torch"),
    py("test_quantize_qwen38_flashnext_cpu", "py-torch"),
    py("test_quantize_qwen4_xebit_cpu", "py-torch"),  # startup log line, expert chunk flags, chunk-size invariance
    py("test_xedraft_trainer_cpu", "py-torch"),  # tools/xedraft drafter, trainer and exporter
    py("test_quantize_o11y_flash_cpu", "py-torch"),
]

# Suites that are in tests/ but are not run here, each with the reason. A reason that starts with KNOWN FAILING
# means the suite is broken today and the gap is open; the runner prints those lines on every run.
EXCLUDED = {
    "test_qwen3_shared_kv_gpu": "needs a GPU (shared-KV Verify kernel vs CPU reference)",
    "test_gemma4_e4b_xmx_parity": "needs a Gemma-4 E4B model directory and a GPU",
    "test_qwen4_plain_batch_parity": "needs a Qwen4 model directory and a GPU",
    "test_qwen4_mtp_handoff": "needs Qwen4 MTP weights and a GPU",
    "test_qwen4_lora_lmhead_gpu": "needs a GPU (lm_head LoRA kernels vs FP64 reference)",
    "test_qwen4_vision_residency_gpu": "needs a GPU (vision weight residency A/B)",
    "test_qwen38_kernels_gpu": "needs a GPU (Level Zero device, compares kernels with CPU references)",
    "test_exl3_dense_prefill_gpu": "needs a GPU and the kernel pack (L2-strip EXL3 prefill kernels vs the per-tile EXL3 prefill kernels)",
    "test_exl3_dec_sk_gpu": "needs a GPU and the kernel pack (Split-K EXL3 dense decode: M invariance, parity with the single-pass kernels, timing)",
    "test_gqa_flash_decode_gpu": "needs a GPU and the kernel pack (128-GRF cooperative SLM FlashDecoding & Qwen3 GDN M1 parity and cold-L2 microbenchmark)",
    "test_fp8_xmx_gpu": "needs a GPU and the kernel pack (multi-row FP8 block-scale XMX GEMM parity and cold-L2 B70 microbenchmark for GLM-5.3 and DeepSeek-V4.1)",
    "test_qwen3_tp_gpu": "needs a GPU pair and a Qwen3 model directory",
    "test_non_p2p_tp_host": "needs a GPU (Host-USM TP collectives)",
    "test_qwen4_qsa_top512": "needs a GPU (QSA top-512 radix selector)",
    "test_nemotron_h_chat_cpu": "needs a NemotronH model directory (its tokenizer.json and chat_template.jinja)",
    "test_nemotron_h_logit_gate": "needs a GPU, a NemotronH xebit4_mixed checkpoint and the CPU reference logits",
    "test_nemotron_h_moe_gpu": "needs a GPU and the kernel pack (NemotronH XeBit4 relu^2 expert chain vs CPU reference)",
    "test_nemotron_h_ops_gpu": "needs a GPU and the kernel pack (NemotronH Mamba-2 / router / norm kernels vs CPU reference)",
    "test_nemotron_h_verify_gpu": "needs a GPU, the kernel pack and a NemotronH model directory (verify + Mamba state commit vs serial decode)",
    "test_argmax_stage1_gpu": "needs a GPU (argmax launch geometry on Level Zero)",
    "test_qwen4_prompt_chunk_parity": "needs a Qwen4 model directory and a GPU",
    "test_gemma4_prompt_chunk_parity": "needs a Gemma-4 model directory and a GPU",
    "test_qwen4_exl3_mtp_prefix_gpu": "needs an Intel GPU and compiled kernel modules",
    "test_qwen4_dflash_pair_parity": "needs a Qwen4 model, a DFlash-2 drafter and a GPU",
    "test_tp2_overlap_fault_recovery": "needs two GPUs, a model and a binary built with -DXE_SERVE_FAULT_INJECT=ON",
    "test_qwen4_multi_slot_graph_cache": "needs a GPU, kernels and a Qwen4 model directory",
    "test_loop_g1": "needs a GPU, kernels and the loop adapter bundle",
    "test_loop_loader": "needs the loop adapter directory as argv[1]",
    "test_prefill_track2_cpu": "KNOWN FAILING: its OpenCL shim needs clang to declare the Intel sub-group builtins; "
                               "stock clang 21 declares OpenCL builtins from a table that omits them, so the kernel "
                               "translation units do not compile (also no clang on this host class by default)",
    "test_http_server": "needs a model directory and the xe-serve binary",
    "test_loop_concurrency": "needs a model, an n-gram table and a GPU",
    "test_loop_g2": "needs a model, the loop bundle and a GPU",
    "test_parity": "needs a model directory and a GPU",
    "test_prefix_cache_parity": "needs a Qwen4 model directory and a GPU",
    "test_mtp_live_prefix": "needs a Qwen4 server with MTP and the prefix cache enabled",
    "test_tier2_split_parity": "needs a Qwen4 model directory and a GPU",
    "test_qwen4_dflash_batch": "needs a model, a drafter and a GPU",
    "test_tp_full_prefill": "needs a model, a prompt file and two GPUs",
    "test_tool_calling": "needs a live server URL (the server needs a model and a GPU)",
    "test_qwen3_verify_kernels_ocl": "needs pyopencl and an Intel OpenCL runtime; prints SKIP and exits 0 without one",
    "test_qwen4_qsa_g12_ocl": "needs pyopencl and an Intel Xe2 GPU (DPAS, 2D block reads); prints SKIP and exits 0 without one",
    "test_deepseek_v41_gpu": "needs a GPU and DeepSeek-V4.1 fixture (full forward GPU parity vs FP32 reference)",
    "test_dsv41_exl3_gpu": "needs a GPU (end-to-end synthetic DeepSeek-V4.1 EXL3 mul1 GPU parity + 3-tier + --pp 2 + YOCO prefill truncation)",
    "test_dsv41_gemm_gpu": "needs a GPU (bitwise parity of the blocked Engram BF16 XMX linear)",
    "test_dsv41_router_mt_gpu": "needs a GPU (DeepSeek-V4.1 multi-token router parity and microbenchmark)",
    "test_dsv41_dspark_gpu": "needs a GPU (real-shape DeepSeek-V4.1 DSpark drafter sub-op parity, cross-pack digests and microbenchmark)",
    "test_dsv41_attn_kernels_gpu": "needs a GPU (DeepSeek-V4.1 indexer score, candidate blocks, top-k and sparse attention exactness + microbenchmark)",
    "test_dsv41_grouped_moe_gpu": "needs a GPU (real-shape DeepSeek-V4.1 grouped vs per-expert EXL3 MoE exactness + microbenchmark)",
    "test_dsv41_repack_gpu": "needs a GPU (real-shape DeepSeek-V4.1 cold-expert GPU repack byte parity vs exl3_pack_supertile + microbenchmark)",
    "test_dsv41_grouped_prefill_moe_gpu": "needs a GPU (real-shape DeepSeek-V4.1 grouped prefill vs per-expert EXL3 MoE exactness + microbenchmark)",
    "test_dsv41_tokenizer": "needs a DeepSeek-V4.1 tokenizer.json and Python transformers (run standalone against 1214/1017 tokenizer)",
    "test_glm53_gpu": "needs a GPU and synthetic GLM-5.3 fixtures (hybrid KDA/DSA, EXL3/FP8, 3-tier and --pp 2 parity)",
    "test_glm53_prefill_gpu": "needs a GPU and a synthetic GLM-5.3 fixture (chunkwise KDA, XMX mHC, strip-tiled wide chunks and the P2P stage hand-off against their fallbacks)",
    "test_glm53_tokenizer": "needs a GLM-5.3 tokenizer.json and Python transformers (run standalone against the zai-org tokenizer)",
}

GROUPS = ("cpp", "py", "py-torch")


def suite_files():
    """Every tests/test_*.cpp and tests/test_*.py stem."""
    return sorted({p.stem for p in (ROOT / "tests").glob("test_*") if p.suffix in (".cpp", ".py")})


def run(cmd, timeout, env=None):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr), time.time() - t0
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"") + (e.stderr or b"")
        out = out.decode(errors="replace") if isinstance(out, bytes) else out
        return 124, out + f"\nTIMEOUT after {timeout}s", time.time() - t0


def _compile_flags(flags):
    """Subset of flags that affect .cpp -> .o compilation (drops link-only -l* and -Wl,*)."""
    return tuple(f for f in flags if not f.startswith("-l") and not f.startswith("-Wl,"))


def _precompile_shared_objects(chosen, build_dir, jobs, compile_timeout):
    """Compile any s.srcs .cpp used by >=2 chosen suites once into a shared .o cache."""
    counts = {}
    for s in chosen:
        if s.kind != "cpp":
            continue
        cf_flags = _compile_flags(s.flags)
        for src in s.srcs:
            key = (src, tuple(s.opt), cf_flags)
            counts[key] = counts.get(key, 0) + 1
    shared_keys = [k for k, n in counts.items() if n >= 2]
    if not shared_keys:
        return {}
    obj_dir = Path(build_dir) / "_shared_objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    cxx = os.environ.get("CXX") or "g++"

    def build_one(idx_key):
        idx, (src, opt, cf_flags) = idx_key
        obj = str(obj_dir / f"s{idx}_{Path(src).stem}.o")
        cmd = [cxx, "-std=c++20", *opt, "-Isrc", "-c", src, *cf_flags, "-o", obj]
        rc, out, _ = run(cmd, compile_timeout)
        return (src, opt, cf_flags), (obj if rc == 0 else None), out

    obj_map = {}
    with cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for key, obj, _out in pool.map(build_one, enumerate(shared_keys)):
            if obj is not None:
                obj_map[key] = obj
    return obj_map


def run_suite(s, build_dir, compile_timeout, run_timeout, shared_objs=None):
    """Returns (ok, seconds, log). A compile failure and a failed run both count as failures."""
    log, t0 = [], time.time()
    if s.kind == "cpp":
        exe = str(Path(build_dir) / s.name)
        cf_flags = _compile_flags(s.flags)
        inputs = []
        for src in s.srcs:
            key = (src, tuple(s.opt), cf_flags)
            inputs.append(shared_objs[key] if shared_objs and key in shared_objs else src)
        cmd = [os.environ.get("CXX") or "g++", "-std=c++20", *s.opt, "-Isrc", f"tests/{s.name}.cpp",
               *inputs, *s.flags, "-o", exe]
        rc, out, _ = run(cmd, compile_timeout)
        if rc != 0:
            return False, time.time() - t0, "COMPILE FAILED: " + " ".join(cmd) + "\n" + out[-3000:]
        for extra in s.env_runs:
            rc, out, _ = run([exe], run_timeout, {**os.environ, **extra})
            tag = f" [{' '.join(f'{k}={v}' for k, v in extra.items())}]" if extra else ""
            if rc != 0:
                return False, time.time() - t0, f"RUN FAILED rc={rc}{tag}\n" + out[-3000:]
            log.append(out)
    else:
        rc, out, _ = run([sys.executable, f"tests/{s.name}.py", *s.flags], run_timeout)
        if rc != 0:
            return False, time.time() - t0, f"RUN FAILED rc={rc}\n" + out[-3000:]
    return True, time.time() - t0, "\n".join(log)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default="cpp,py", help="comma list of cpp, py, py-torch, or all (default cpp,py)")
    ap.add_argument("--only", default="", help="comma list of suite names")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--compile-timeout", type=int, default=300)
    ap.add_argument("--run-timeout", type=int, default=120)
    ap.add_argument("--list", action="store_true", help="print suites and exclusions, run nothing")
    args = ap.parse_args()

    groups = set(GROUPS if args.group == "all" else args.group.split(","))
    if not groups <= set(GROUPS):
        ap.error(f"unknown group in {args.group!r}; use {', '.join(GROUPS)} or all")
    only = {x for x in args.only.split(",") if x}
    unknown = only - {s.name for s in SUITES}
    if unknown:
        ap.error("unknown suite: " + ", ".join(sorted(unknown)))
    chosen = [s for s in SUITES if s.kind in groups and (not only or s.name in only)]

    print(f"cpu_suites: {len(chosen)} suites, groups={','.join(sorted(groups))}, jobs={args.jobs}", flush=True)
    for name, why in EXCLUDED.items():
        if why.startswith("KNOWN FAILING"):
            print(f"[WARN] {name} is excluded and failing: {why}", flush=True)
    if args.list:
        for s in SUITES:
            print(f"  {s.kind:9s} {s.name}")
        for n, why in EXCLUDED.items():
            print(f"  excluded  {n}: {why}")
        return 0

    build_dir = tempfile.mkdtemp(prefix="xe_cpu_suites_")
    failed, t0 = [], time.time()
    try:
        shared_objs = _precompile_shared_objects(chosen, build_dir, args.jobs, args.compile_timeout)
        with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = {pool.submit(run_suite, s, build_dir, args.compile_timeout, args.run_timeout, shared_objs): s for s in chosen}
            for fut in cf.as_completed(futs):
                s = futs[fut]
                ok, dt, log = fut.result()
                print(f"[{'PASS' if ok else 'FAIL'}] {s.name:40s} {dt:6.1f}s", flush=True)
                if not ok:
                    failed.append(s.name)
                    print(log, flush=True)
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)
    print(f"cpu_suites: {len(chosen) - len(failed)}/{len(chosen)} passed in {time.time() - t0:.0f}s", flush=True)
    if failed:
        print("FAILED: " + ", ".join(sorted(failed)), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
