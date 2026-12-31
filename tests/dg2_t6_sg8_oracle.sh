#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
#
# Builds and runs the DG2 SG8 T6 LMH/PLE/dense numeric oracle on the local
# Arc A770/A770M. Docker only, discrete card only (pci 0x5690); only the dGPU
# render node is exposed to the container.
#
#   tests/dg2_t6_sg8_oracle.sh
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
python3 "$repo/tests/dg2_t6_sg8_layout_cpu.py"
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
ctx=$(mktemp -d "${TMPDIR:-/tmp}/t6-sg8.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
mkdir -p "$ctx/kernels"
cp "$repo/kernels/qwen4_ops.cl" "$repo/kernels/qwen4_i8_tiers.cl" "$repo/kernels/qwen4_multislot.cl" \
   "$repo/kernels/dg2_block_io.h" "$repo/kernels/dg2_dpas.h" "$repo/kernels/dg2_hc_sg8.h" \
   "$repo/kernels/dg2_lmh_sg8.h" "$repo/kernels/dg2_sg8_ops.h" "$ctx/kernels/"
cp "$repo/tests/dg2_t6_sg8_oracle_host.cpp" "$repo/tests/Dockerfile.t6_sg8" "$ctx/"
img=xe-t6-sg8-dpas:dg2
docker build -q -f "$ctx/Dockerfile.t6_sg8" -t "$img" "$ctx" >/dev/null
exec docker run --rm --device "$render" \
  --group-add "$(getent group render | cut -d: -f3)" \
  "$img"
