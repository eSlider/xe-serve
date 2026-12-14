#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
#
# Builds and runs the DG2 2-D block IO oracle (tests/dg2_block_io_oracle.cl)
# against the Level Zero runtime on the local Arc A770/A770M. Docker only.
#
#   tests/dg2_block_io_oracle.sh
#
# Exit code 0 means every variant matched the SPV_INTEL_2d_block_io mapping.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ctx=$(mktemp -d "${TMPDIR:-/tmp}/dg2-oracle.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
cp "$repo/kernels/dg2_block_io.h" "$repo/tests/dg2_block_io_oracle.cl" \
   "$repo/tests/dg2_block_io_oracle_host.cpp" "$ctx/"
img=xe-oracle:dg2
docker build -q -f "$repo/tests/Dockerfile.oracle" -t "$img" "$ctx" >/dev/null
exec docker run --rm --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  "$img"
