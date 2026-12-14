#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

# Reproducible release bundle packer for xe-serve.
# Packages build/xe-serve + all 78 verified Xe2 kernel binaries (26 required modules)
# + LICENSE + NOTICE + SHA256SUMS into xe-serve-v<VER>-linux-x86_64.tar.gz
# with deterministic permissions, deterministic tar metadata, and zero symlinks (tar -h).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION=""
BINARY_PATH="${REPO_ROOT}/build/xe-serve"
KERNELS_DIR="${REPO_ROOT}/kernels"
OUT_DIR="${REPO_ROOT}/dist"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: tools/package_release_bundle.sh [options]

Packages a self-contained Linux x86_64 prebuilt release bundle:
  xe-serve-v<VER>-linux-x86_64.tar.gz
containing:
  bin/xe-serve          (0755)
  kernels/*.{spv,bin}   (78 files across 26 required modules, 0644)
  LICENSE, NOTICE       (0644)
  SHA256SUMS            (0644, verified before archiving)

Options:
  --version <vX.Y.Z>    Release version tag (default: parsed from src/version.hpp)
  --binary <path>       Path to Release xe-serve binary (default: build/xe-serve)
  --kernels-dir <dir>   Directory holding compiled .spv/.bin files (default: kernels)
  --out-dir <dir>       Output directory for tarball + .sha256 (default: dist)
  --dry-run             Validate layout and print bundle plan without writing files
  -h, --help            Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --version)
      [ $# -ge 2 ] || { echo "Error: missing value for --version" >&2; exit 1; }
      VERSION="$2"; shift 2 ;;
    --binary)
      [ $# -ge 2 ] || { echo "Error: missing value for --binary" >&2; exit 1; }
      BINARY_PATH="$2"; shift 2 ;;
    --kernels-dir)
      [ $# -ge 2 ] || { echo "Error: missing value for --kernels-dir" >&2; exit 1; }
      KERNELS_DIR="$2"; shift 2 ;;
    --out-dir)
      [ $# -ge 2 ] || { echo "Error: missing value for --out-dir" >&2; exit 1; }
      OUT_DIR="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Error: unknown option: $1" >&2
      usage >&2
      exit 1 ;;
  esac
done

# Resolve default version from src/version.hpp.
if [ -z "$VERSION" ]; then
  ver_raw="$(sed -n 's/^#define[[:space:]]\+XE_SERVE_VERSION[[:space:]]\+"\([^"]\+\)".*/\1/p' "${REPO_ROOT}/src/version.hpp" | head -n 1)"
  if [ -z "$ver_raw" ]; then
    echo "Error: could not parse XE_SERVE_VERSION from src/version.hpp" >&2
    exit 1
  fi
  VERSION="v${ver_raw#v}"
else
  VERSION="v${VERSION#v}"
fi

# Parse required KERNEL_STEMS directly from install.sh (single source of truth).
KERNEL_STEMS="$(sed -n 's/^KERNEL_STEMS="\([^"]\+\)".*/\1/p' "${REPO_ROOT}/install.sh" | head -n 1)"
if [ -z "$KERNEL_STEMS" ]; then
  echo "Error: could not parse KERNEL_STEMS from install.sh" >&2
  exit 1
fi

expected_kernels=()
for stem in $KERNEL_STEMS; do
  expected_kernels+=("${stem}.spv" "${stem}_bmg_g21.bin" "${stem}_bmg_g31.bin")
done
total_expected_kernels="${#expected_kernels[@]}"
if [ "$total_expected_kernels" -ne 87 ]; then
  echo "Error: expected 87 kernel files (29 stems x 3), got ${total_expected_kernels}" >&2
  exit 1
fi

BUNDLE_DIR="xe-serve-${VERSION}-linux-x86_64"
OUT_TAR="${OUT_DIR}/${BUNDLE_DIR}.tar.gz"

# Verify LICENSE and NOTICE (Apache-2.0 sections 4(a) and 4(d)).
for legal in LICENSE NOTICE; do
  if [ ! -f "${REPO_ROOT}/${legal}" ]; then
    echo "Error: required file missing from repo root: ${legal}" >&2
    exit 1
  fi
done

binary_ok=0
if [ -f "$BINARY_PATH" ] && [ -x "$BINARY_PATH" ]; then
  binary_ok=1
fi

present_kernels=0
missing_kernels=()
for kf in "${expected_kernels[@]}"; do
  if [ -f "${KERNELS_DIR}/${kf}" ]; then
    present_kernels=$((present_kernels + 1))
  else
    missing_kernels+=("$kf")
  fi
done

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] xe-serve release bundle plan:"
  echo "  version:     ${VERSION}"
  echo "  bundle_dir:  ${BUNDLE_DIR}"
  echo "  output:      ${OUT_TAR}"
  echo "  binary:      ${BINARY_PATH} ($([ "$binary_ok" -eq 1 ] && echo "ready, mode 0755" || echo "MISSING"))"
  echo "  kernels:     ${present_kernels}/${total_expected_kernels} present in ${KERNELS_DIR} (mode 0644)"
  echo "  legal:       LICENSE, NOTICE (present, mode 0644)"
  echo "  manifest:    SHA256SUMS (mode 0644, 81 entries)"
  echo "  archive:     tar -h (zero symlinks, deterministic owner/mtime/sort, gzip -n -9)"
  if [ "${#missing_kernels[@]}" -gt 0 ]; then
    echo "  missing_k:   first missing: ${missing_kernels[0]} (${#missing_kernels[@]} total missing)"
  fi
  exit 0
fi

if [ "$binary_ok" -ne 1 ]; then
  echo "Error: executable binary not found at ${BINARY_PATH}" >&2
  echo "Build it first with: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j" >&2
  exit 1
fi

if [ "${#missing_kernels[@]}" -gt 0 ]; then
  echo "Error: missing ${#missing_kernels[@]}/${total_expected_kernels} required kernel files in ${KERNELS_DIR} (first: ${missing_kernels[0]})" >&2
  echo "Build or fetch the verified kernel pack first via ./install.sh or bash kernels/build_all.sh." >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

STAGE="${TMP_DIR}/${BUNDLE_DIR}"
mkdir -p "${STAGE}/bin" "${STAGE}/kernels"

# Copy regular contents, dereferencing any source symlinks (-L), and pin deterministic permissions.
cp -L "$BINARY_PATH" "${STAGE}/bin/xe-serve"
chmod 0755 "${STAGE}/bin/xe-serve"

for kf in "${expected_kernels[@]}"; do
  cp -L "${KERNELS_DIR}/${kf}" "${STAGE}/kernels/${kf}"
  chmod 0644 "${STAGE}/kernels/${kf}"
done

cp -L "${REPO_ROOT}/LICENSE" "${STAGE}/LICENSE"
cp -L "${REPO_ROOT}/NOTICE"  "${STAGE}/NOTICE"
chmod 0644 "${STAGE}/LICENSE" "${STAGE}/NOTICE"

# Guarantee zero symlinks inside staging tree.
if [ -n "$(find "$STAGE" -type l)" ]; then
  echo "Error: symlink detected inside bundle staging tree" >&2
  exit 1
fi

# Generate deterministic SHA256SUMS and verify it before archiving.
(
  cd "$STAGE"
  LC_ALL=C find bin kernels LICENSE NOTICE -type f | LC_ALL=C sort | xargs sha256sum > SHA256SUMS
  chmod 0644 SHA256SUMS
  sha256sum -c SHA256SUMS >/dev/null
)

mkdir -p "$OUT_DIR"
TMP_TAR="${OUT_TAR}.tmp.$$"
trap 'rm -rf "$TMP_DIR" "$TMP_TAR"' EXIT

# Deterministic archive with tar -h (dereference, zero symlinks) and gzip -n (no timestamp).
tar -h \
  --sort=name \
  --owner=0 \
  --group=0 \
  --numeric-owner \
  --mtime='UTC 2026-01-01' \
  -C "$TMP_DIR" \
  -cf - "$BUNDLE_DIR" | gzip -n -9 > "$TMP_TAR"

# Verify archive contains zero symlinks.
if tar -tzvf "$TMP_TAR" | grep -q '^l'; then
  echo "Error: generated tarball contains a symlink entry" >&2
  exit 1
fi

mv -f "$TMP_TAR" "$OUT_TAR"
TAR_SHA="$(sha256sum "$OUT_TAR" | awk '{print $1}')"
printf '%s  %s\n' "$TAR_SHA" "$(basename "$OUT_TAR")" > "${OUT_TAR}.sha256"

TAR_SIZE="$(stat -c %s "$OUT_TAR")"
echo "Packaged release bundle:"
echo "  tarball: ${OUT_TAR} (${TAR_SIZE} bytes)"
echo "  sha256:  ${TAR_SHA}"
echo "  files:   1 binary + ${total_expected_kernels} kernels + LICENSE + NOTICE + SHA256SUMS"
