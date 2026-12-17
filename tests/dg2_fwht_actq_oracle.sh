#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
#
# Builds and runs the DG2 fused_fwht128_actq / fused_fwht128_actq16 spill-removal
# oracle on the local Arc A770/A770M. Docker only, discrete card only (pci 0x5690);
# only the dGPU render node is exposed to the container.
#
#   tests/dg2_fwht_actq_oracle.sh
#
# Optional baseline-vs-candidate bit-exact parity: point FWHT_ACTQ_BASELINE_KERNELS
# at a directory containing hf_int4_kernels_acm_g10.bin and
# hf_int4_kernels_decode128_acm_g10.bin (mounted read-only at /baseline).
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ctx=$(mktemp -d "${TMPDIR:-/tmp}/fwht-actq.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
mkdir -p "$ctx/kernels"
cp "$repo/kernels/hf_int4_kernels.cl" "$repo/kernels/dg2_block_io.h" "$repo/kernels/dg2_dpas.h" "$ctx/kernels/"
cp "$repo/tests/dg2_fwht_actq_oracle_host.cpp" "$repo/tests/Dockerfile.fwht_actq" "$ctx/"
img=xe-fwht-actq:dg2
docker build -q -f "$ctx/Dockerfile.fwht_actq" -t "$img" "$ctx" >/dev/null
node=""
for dev in /sys/class/drm/renderD*/device; do
    [ -r "$dev/device" ] || continue
    [ "$(cat "$dev/device")" = "0x5690" ] || continue
    node="/dev/dri/$(basename "$(dirname "$dev")")"
    break
done
[ -n "$node" ] || { echo "no Arc A770/A770M (pci 0x5690) render node found" >&2; exit 2; }
run_args=(--rm --device "$node" --group-add "$(getent group render | cut -d: -f3)")
if [ -n "${FWHT_ACTQ_BASELINE_KERNELS:-}" ]; then
    for f in hf_int4_kernels_acm_g10.bin hf_int4_kernels_decode128_acm_g10.bin; do
        [ -r "$FWHT_ACTQ_BASELINE_KERNELS/$f" ] || {
            echo "missing baseline module: $FWHT_ACTQ_BASELINE_KERNELS/$f" >&2
            exit 2
        }
    done
    run_args+=(-v "$FWHT_ACTQ_BASELINE_KERNELS:/baseline:ro")
fi
exec docker run "${run_args[@]}" "$img"
