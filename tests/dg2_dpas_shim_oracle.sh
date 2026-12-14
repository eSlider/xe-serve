#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
#
# Builds and runs the DG2 SG16 DPAS FMA-shim numeric oracle on the local Arc
# A770/A770M. Docker only, discrete card only (pci 0x5690).
#
#   tests/dg2_dpas_shim_oracle.sh
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ctx=$(mktemp -d "${TMPDIR:-/tmp}/dg2-dpas-shim.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
mkdir -p "$ctx/kernels"
cp "$repo/kernels/dg2_dpas.h" "$ctx/kernels/"
cp "$repo/tests/dg2_dpas_shim_oracle.cl" "$repo/tests/dg2_dpas_shim_oracle_host.cpp" \
   "$repo/tests/Dockerfile.dpas_shim" "$ctx/"
img=xe-dpas-shim:dg2
docker build -q -f "$ctx/Dockerfile.dpas_shim" -t "$img" "$ctx" >/dev/null
exec docker run --rm --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  "$img"
