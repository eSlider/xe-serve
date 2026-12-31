#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
#
# Bit-exact old-vs-new parity oracle for qwen4_qsa_sparse_attn_stage1_i8 and
# qwen4_qsa_topk512_select (+ hist/collect routing) on the local Arc A770/A770M
# (pci 0x5690). Each kernel directory must contain qwen4_ops_acm_g10.bin and
# qwen4_ops_decode128_acm_g10.bin.
#
#   tests/dg2_qsa_sparse_oracle.sh <old_kernel_dir> <new_kernel_dir>
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "usage: $0 <old_kernel_dir> <new_kernel_dir>" >&2
    exit 2
fi
old=$(cd "$1" && pwd)
new=$(cd "$2" && pwd)
repo=$(cd "$(dirname "$0")/.." && pwd)
for f in qwen4_ops_acm_g10.bin qwen4_ops_decode128_acm_g10.bin; do
    [ -f "$old/$f" ] || { echo "missing $old/$f" >&2; exit 2; }
    [ -f "$new/$f" ] || { echo "missing $new/$f" >&2; exit 2; }
done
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
ctx=$(mktemp -d "${TMPDIR:-/tmp}/qsa-sparse-oracle.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
cp "$repo/tests/dg2_qsa_sparse_oracle_host.cpp" "$repo/tests/Dockerfile.qsa_sparse" "$ctx/"
img=xe-qsa-sparse-parity:dg2
docker build -q -f "$ctx/Dockerfile.qsa_sparse" -t "$img" "$ctx" >/dev/null
exec docker run --rm --device "$render" \
  --group-add "$(getent group render | cut -d: -f3)" \
  -v "$old:/old:ro" -v "$new:/new:ro" \
  "$img" \
  /old/qwen4_ops_decode128_acm_g10.bin /new/qwen4_ops_decode128_acm_g10.bin \
  /old/qwen4_ops_acm_g10.bin /new/qwen4_ops_acm_g10.bin
