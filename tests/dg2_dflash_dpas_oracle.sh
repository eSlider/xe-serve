#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
#
# Builds and runs the DG2 Qwen4 DFlash-2 SG8 DPAS numeric oracle on the local
# Arc A770/A770M. Docker only, discrete card only (pci 0x5690).
#
#   tests/dg2_dflash_dpas_oracle.sh
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ctx=$(mktemp -d "${TMPDIR:-/tmp}/dflash-dpas.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
mkdir -p "$ctx/kernels"
cp "$repo/kernels/qwen4_dflash2.cl" "$repo/kernels/dg2_block_io.h" "$repo/kernels/dg2_dpas.h" "$ctx/kernels/"
cp "$repo/tests/dg2_dflash_dpas_oracle_host.cpp" "$repo/tests/Dockerfile.dflash_dpas" "$ctx/"
img=xe-dflash-dpas:dg2
docker build -q -f "$ctx/Dockerfile.dflash_dpas" -t "$img" "$ctx" >/dev/null
exec docker run --rm --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  "$img"
