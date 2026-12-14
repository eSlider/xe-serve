#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
#
# Builds and runs the DG2 SG8 XeBit3 row-set long-M MoE oracle on the local
# Arc A770/A770M. Docker only, discrete card only (pci 0x5690).
#
#   tests/dg2_moe_rowset_oracle.sh
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ctx=$(mktemp -d "${TMPDIR:-/tmp}/moe-rowset.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
mkdir -p "$ctx/kernels"
cp "$repo"/kernels/*.h "$repo/kernels/qwen4_dg2_sg8.cl" "$ctx/kernels/"
cp "$repo/tests/dg2_moe_rowset_oracle_host.cpp" "$repo/tests/Dockerfile.moe_rowset" "$ctx/"
img=xe-moe-rowset:dg2
docker build -q -f "$ctx/Dockerfile.moe_rowset" -t "$img" "$ctx" >/dev/null
exec docker run --rm --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  "$img"
