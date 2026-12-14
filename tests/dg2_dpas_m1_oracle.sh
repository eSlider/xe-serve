#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
#
# Builds and runs the DG2 DPAS M=1 oracle (tests/dg2_dpas_m1_oracle.cl) against
# the Level Zero runtime on the local Arc A770/A770M. Docker only, discrete card
# only (pci 0x5690 - the host refuses an integrated GPU).
#
#   tests/dg2_dpas_m1_oracle.sh
#
# Exit code 0 means every DPAS probe and every GEMV case matched its CPU model.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ctx=$(mktemp -d "${TMPDIR:-/tmp}/dg2-dpas-m1.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
cp "$repo/kernels/dg2_block_io.h" "$repo/kernels/dg2_dpas.h" "$repo/kernels/qwen4_ops.cl" \
   "$repo/tests/dg2_dpas_m1_oracle.cl" "$repo/tests/dg2_dpas_m1_oracle_host.cpp" "$ctx/"
img=xe-dpas-m1:dg2
docker build -q -f "$repo/tests/Dockerfile.dpas_m1" -t "$img" "$ctx" >/dev/null
exec docker run --rm --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  "$img"
