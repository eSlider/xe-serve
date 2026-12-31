#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
#
# Builds and runs the DG2 SG8 W8G32 Hyper-Connection DPAS numeric oracle on
# the local Arc A770/A770M. Docker only, discrete card only (pci 0x5690); only
# the dGPU render node is exposed to the container.
#
#   tests/dg2_hc_dpas_oracle.sh
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
render=""
for node in /sys/class/drm/renderD*/device; do
    ven=$(cat "$node/vendor" 2>/dev/null || true)
    dev=$(cat "$node/device" 2>/dev/null || true)
    if [ "$ven" = "0x8086" ] && [ "$dev" = "0x5690" ]; then
        render=/dev/dri/$(basename "$(dirname "$node")")
        break
    fi
done
[ -n "$render" ] || { echo "no DG2 render node (pci 0x5690) found" >&2; exit 2; }
ctx=$(mktemp -d "${TMPDIR:-/tmp}/hc-dpas.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
mkdir -p "$ctx/kernels"
cp "$repo/kernels/qwen4_i8_tiers.cl" "$repo/kernels/dg2_block_io.h" "$repo/kernels/dg2_dpas.h" \
   "$repo/kernels/dg2_hc_sg8.h" "$repo/kernels/dg2_lmh_sg8.h" "$ctx/kernels/"
cp "$repo/tests/dg2_hc_dpas_oracle_host.cpp" "$repo/tests/Dockerfile.hc_dpas" "$ctx/"
img=xe-hc-dpas:dg2
docker build -q -f "$ctx/Dockerfile.hc_dpas" -t "$img" "$ctx" >/dev/null
exec docker run --rm --device "$render" \
  --group-add "$(getent group render | cut -d: -f3)" \
  "$img"
