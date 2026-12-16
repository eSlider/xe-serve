#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
#
# Builds (CPU-only) and runs the DG2 Qwen4 decode cold-KV slab numeric oracle on
# the local Arc A770M. Docker only, discrete DG2 only (PCI 0x5690): only the
# exact DG2 nodes /dev/dri/renderD129 and /dev/dri/card1 are exposed, never
# /dev/dri as a whole and never the integrated GPU (0x46a6). No SYCL.
#
#   tests/dg2_slab_oracle.sh [--build-only]
#
# --build-only compiles the Docker image (and, inside the image build, the host
# oracle and the acm_g10 kernel module) without starting any container; useful
# for CPU-only validation. Without --build-only it runs the oracle and exits 0
# only when every baseline-vs-slab check is byte-exact.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
build_only=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --build-only)
            build_only=1
            shift
            ;;
        -h|--help)
            sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

render=/dev/dri/renderD129
card=/dev/dri/card1
[ -e "$render" ] || { echo "missing DG2 render node $render" >&2; exit 2; }
[ -e "$card" ] || { echo "missing DG2 card node $card" >&2; exit 2; }
prender=$(readlink -f "/sys/class/drm/renderD129/device" 2>/dev/null || true)
pcard=$(readlink -f "/sys/class/drm/card1/device" 2>/dev/null || true)
[ -n "$prender" ] && [ "$prender" = "$pcard" ] || {
    echo "renderD129 and card1 are not the same DRM device" >&2; exit 2;
}
ven=$(cat "/sys/class/drm/renderD129/device/vendor" 2>/dev/null || true)
dev=$(cat "/sys/class/drm/renderD129/device/device" 2>/dev/null || true)
[ "$ven" = "0x8086" ] && [ "$dev" = "0x5690" ] || {
    echo "renderD129/card1 is not DG2 pci 0x5690 (vendor=$ven device=$dev)" >&2; exit 2;
}

ctx=$(mktemp -d "${TMPDIR:-/tmp}/slab-oracle.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
mkdir -p "$ctx/kernels"
cp "$repo/kernels/qwen4_ops.cl" "$repo/kernels/dg2_block_io.h" \
   "$repo/kernels/dg2_dpas.h" "$repo/kernels/dg2_sg8_ops.h" "$ctx/kernels/"
cp "$repo/src/qwen4_slab_layout.hpp" "$repo/tests/dg2_slab_oracle_host.cpp" \
   "$repo/tests/Dockerfile.slab_oracle" "$ctx/"
img=xe-slab-oracle:dg2
echo "[slab-oracle] building $img (CPU-only) from $ctx" >&2
docker build -q -f "$ctx/Dockerfile.slab_oracle" -t "$img" "$ctx" >/dev/null
if [ "$build_only" -eq 1 ]; then
    echo "[slab-oracle] build-only complete; DG2 nodes: $render $card" >&2
    exit 0
fi

echo "[slab-oracle] running on DG2 nodes: $render $card" >&2
exec docker run --rm \
  --device "$render" \
  --device "$card" \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video | cut -d: -f3)" \
  --ulimit memlock=-1:-1 \
  "$img"
