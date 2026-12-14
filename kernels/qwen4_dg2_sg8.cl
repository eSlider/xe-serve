// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DG2 / Xe-HPG SG8 native-DPAS module.  Isolated from qwen4_ops and
// hf_int4_kernels so IGC's require_disable_eufusion flag (set for modules
// containing native DPAS) does not apply to those modules' decode kernels.
// Host Qwen4Engine loads these six kernels from qwen4_dg2_sg8 only on acm_g10.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

#include "dg2_qsa_gdn_sg8.h"
#include "dg2_hf_dpas_sg8.h"
#include "dg2_moe_rowset_sg8.h"
