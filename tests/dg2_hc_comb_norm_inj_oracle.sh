#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
#
# Builds and runs the DG2 qwen4_hc_comb_norm_inj_bf16 oracle on the local Arc
# A770/A770M. Docker only, discrete card only (pci 0x5690); only the dGPU render
# node is exposed to the container.
#
#   tests/dg2_hc_comb_norm_inj_oracle.sh
#
# Optional baseline-vs-candidate cross-module parity: point
# HC_COMB_NORM_INJ_BASELINE_KERNELS at a directory containing the baseline acm_g10
# modules qwen4_ops_acm_g10.bin and qwen4_ops_decode128_acm_g10.bin. They are
# mounted read-only at /baseline and compared bit-for-bit with the candidate
# 256-GRF and 128-GRF modules built from this tree.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ctx=$(mktemp -d "${TMPDIR:-/tmp}/hc-comb-norm-inj.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
mkdir -p "$ctx/kernels"
cp "$repo/kernels/qwen4_ops.cl" "$repo/kernels/dg2_block_io.h" \
   "$repo/kernels/dg2_dpas.h" "$repo/kernels/dg2_sg8_ops.h" "$ctx/kernels/"
cp "$repo/tests/dg2_hc_comb_norm_inj_oracle_host.cpp" \
   "$repo/tests/Dockerfile.hc_comb_norm_inj" "$ctx/"
img=xe-hc-comb-norm-inj:dg2
docker build -q -f "$ctx/Dockerfile.hc_comb_norm_inj" -t "$img" "$ctx" >/dev/null
node=""
for dev in /sys/class/drm/renderD*/device; do
    [ -r "$dev/device" ] || continue
    [ "$(cat "$dev/device")" = "0x5690" ] || continue
    node="/dev/dri/$(basename "$(dirname "$dev")")"
    break
done
[ -n "$node" ] || { echo "no Arc A770/A770M (pci 0x5690) render node found" >&2; exit 2; }
run_args=(--rm --device "$node" --group-add "$(getent group render | cut -d: -f3)")
if [ -n "${HC_COMB_NORM_INJ_BASELINE_KERNELS:-}" ]; then
    for f in qwen4_ops_acm_g10.bin qwen4_ops_decode128_acm_g10.bin; do
        [ -r "$HC_COMB_NORM_INJ_BASELINE_KERNELS/$f" ] || {
            echo "missing baseline module: $HC_COMB_NORM_INJ_BASELINE_KERNELS/$f" >&2
            exit 2
        }
    done
    run_args+=(-v "$HC_COMB_NORM_INJ_BASELINE_KERNELS:/baseline:ro")
fi
exec docker run "${run_args[@]}" "$img"
