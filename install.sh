#!/usr/bin/env bash
set -euo pipefail

# xe-serve installer — native C++20 binary (no Python runtime or PyTorch required; optional GHCR Docker image available).
# Checks toolchain + Intel Level Zero + GPU permissions, prepares Xe2 kernels
# (reusing complete local kernels, building with ocloc+python3, or downloading
# a compatible SHA-256-verified release pack), builds Release binary, and checks GPUs.

# Release version and compatible prebuilt kernel pack (105 required / 111 total files across 35 required + 2 optional modules, 0 B spill on bmg_g21 and bmg_g31 + SPIR-V).
XE_SERVE_VERSION="v0.16.1"
KERNEL_PACK_VERSION="v0.16.1"
KERNELS_SHA256="91487e82e8723971c4a2924fc89399427a8b77d68f7de2b1da08735061e03158"
PREBUILT_BUNDLE_SHA256=""
INSTALL_BIN=0
PREBUILT=0
PREBUILT_BUNDLE=""
PREBUILT_SHA256_ARG=""
PREBUILT_PREFIX="${HOME}/.local/share/xe-serve"
PREBUILT_BIN_DIR="${HOME}/.local/bin"

# Every module kernels/build_all.sh builds (tests/test_kernel_manifest.py keeps the two lists equal).
KERNEL_STEMS="xe2_ops inkling2_ops inkling2_ops_decode128 qwen3_gdn qwen3_dflash2 qwen4_dflash2 qwen4_dflash2_decode128 dflash_xmx inkling2_dspark xebit3_kernels xebit3_kernels_decode128 hf_int4_kernels hf_int4_kernels_decode128 qwen4_ops qwen4_ops_decode128 qwen4_kv_int4 qwen4_kv_int4_decode128 qwen4_kv_manifold qwen4_kv_manifold_decode128 qwen4_loop qwen4_vision qwen4_moe_kernels qwen4_moe_kernels_decode128 qwen4_i8_tiers qwen4_i8_tiers_decode128 qwen4_multislot qwen4_exl3 qwen4_exl3_decode128 exl3_dense_prefill_l2 glm5_next_ops glm5_next_ops_decode128 deepseek_v41_ops deepseek_v41_ops_decode128 nemochonk_ops nemochonk_ops_decode128"
OPTIONAL_KERNEL_STEMS="qwen3_verify_shared_kv xe2_ops_decode128 qwen4_dg2_sg8"

# Prints the first required module that lacks a binary in the given directory (default: kernels).
missing_kernel() {
  local dir="${1:-kernels}"
  local stem
  for stem in $KERNEL_STEMS; do
    if [ ! -f "${dir}/${stem}.spv" ] || [ ! -f "${dir}/${stem}_bmg_g21.bin" ] || [ ! -f "${dir}/${stem}_bmg_g31.bin" ]; then
      echo "$stem"
      return 0
    fi
  done
}

has_level_zero_loader() {
  local ldcfg
  ldcfg="$(command -v ldconfig 2>/dev/null || ([ -x /sbin/ldconfig ] && echo /sbin/ldconfig) || ([ -x /usr/sbin/ldconfig ] && echo /usr/sbin/ldconfig) || true)"
  if [ -n "$ldcfg" ] && "$ldcfg" -p 2>/dev/null | grep -q "libze_loader\.so"; then
    return 0
  elif compgen -G "/usr/lib/*/libze_loader.so*" >/dev/null 2>&1 || compgen -G "/usr/lib64/libze_loader.so*" >/dev/null 2>&1 || compgen -G "/usr/lib/libze_loader.so*" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --install-bin) INSTALL_BIN=1; shift ;;
    --prebuilt) PREBUILT=1; INSTALL_BIN=1; shift ;;
    --bundle)
      [ $# -ge 2 ] || { echo "Error: missing value for --bundle" >&2; exit 1; }
      PREBUILT=1; INSTALL_BIN=1; PREBUILT_BUNDLE="$2"; shift 2 ;;
    --bundle-sha256)
      [ $# -ge 2 ] || { echo "Error: missing value for --bundle-sha256" >&2; exit 1; }
      PREBUILT_SHA256_ARG="$2"; shift 2 ;;
    --prefix)
      [ $# -ge 2 ] || { echo "Error: missing value for --prefix" >&2; exit 1; }
      PREBUILT_PREFIX="$2"; shift 2 ;;
    --bin-dir)
      [ $# -ge 2 ] || { echo "Error: missing value for --bin-dir" >&2; exit 1; }
      PREBUILT_BIN_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: ./install.sh [--install-bin] | [--prebuilt [--bundle <tar.gz>] [--bundle-sha256 <hex>] [--prefix <dir>] [--bin-dir <dir>]]"
      echo "  Default: builds build/xe-serve from source, ensures Xe2 AOT + SPIR-V kernels are present, and verifies Intel GPU detection."
      echo "  --install-bin       Also symlink ~/.local/bin/xe-serve (so 'xe-serve' is in PATH)."
      echo "  --prebuilt          Install SHA-256-verified prebuilt xe-serve binary + 105 Xe2 kernels (no cmake/g++ required)."
      echo "  --bundle <tar.gz>   Use a local prebuilt bundle archive created by tools/package_release_bundle.sh (implies --prebuilt)."
      echo "  --bundle-sha256 HEX Expected SHA-256 hex digest for the prebuilt tarball."
      echo "  --prefix <dir>      Install directory for --prebuilt (default: ~/.local/share/xe-serve)."
      echo "  --bin-dir <dir>     Symlink directory for --prebuilt (default: ~/.local/bin)."
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

install_prebuilt() {
  echo "==> Checking runtime dependencies (Intel Level Zero loader; no cmake/g++ needed)..."
  if ! has_level_zero_loader; then
    echo "Warning: libze_loader.so was not found in standard library paths." >&2
    echo "Install Intel Level Zero runtime packages before running GPU inference:" >&2
    echo "  Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y libze1 intel-opencl-icd libze-intel-gpu1" >&2
    echo "  Fedora:        sudo dnf install -y oneapi-level-zero intel-compute-runtime" >&2
    echo "  Arch:          sudo pacman -S level-zero-loader intel-compute-runtime" >&2
  fi
  if [ -e /dev/dri/renderD128 ] && [ ! -r /dev/dri/renderD128 ]; then
    echo "[WARNING] /dev/dri/renderD128 is not readable by $(whoami)." >&2
    echo "          Run: sudo usermod -aG render,video $USER && newgrp render" >&2
  fi

  local expected_sha="${PREBUILT_SHA256_ARG:-$PREBUILT_BUNDLE_SHA256}"
  local tmp_tar="" tmp_dir="" tar_path=""
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir" ${tmp_tar:+"$tmp_tar"}' RETURN

  if [ -n "$PREBUILT_BUNDLE" ]; then
    if [ ! -f "$PREBUILT_BUNDLE" ]; then
      echo "Error: prebuilt bundle not found: ${PREBUILT_BUNDLE}" >&2
      exit 1
    fi
    tar_path="$PREBUILT_BUNDLE"
    if [ -z "$expected_sha" ] && [ -f "${PREBUILT_BUNDLE}.sha256" ]; then
      expected_sha="$(awk '{print $1}' "${PREBUILT_BUNDLE}.sha256" | head -n 1)"
    fi
  else
    if [ -z "$expected_sha" ]; then
      echo "Error: No SHA-256 is pinned for the prebuilt ${XE_SERVE_VERSION} release tarball in this checkout." >&2
      echo "Pass --bundle-sha256 <sha256> from the GitHub Release page, --bundle <local.tar.gz>, or build from source via ./install.sh --install-bin." >&2
      exit 1
    fi
    local tarball="xe-serve-${XE_SERVE_VERSION}-linux-x86_64.tar.gz"
    local url="https://github.com/SergiioB/xe-serve/releases/download/${XE_SERVE_VERSION}/${tarball}"
    if ! command -v curl >/dev/null 2>&1; then
      echo "Error: curl is required to download ${url}." >&2
      exit 1
    fi
    tmp_tar="$(mktemp)"
    echo "==> Downloading prebuilt bundle (${tarball})..."
    if ! curl -fL "$url" -o "$tmp_tar"; then
      echo "Error: failed to download ${url}." >&2
      echo "You can build from source instead via: ./install.sh --install-bin" >&2
      exit 1
    fi
    tar_path="$tmp_tar"
  fi

  if [ -n "$expected_sha" ]; then
    local got_sha
    got_sha="$(sha256sum "$tar_path" | awk '{print $1}')"
    if [ "$got_sha" != "$expected_sha" ]; then
      echo "Error: SHA-256 mismatch for ${tar_path} (got ${got_sha}, expected ${expected_sha})" >&2
      exit 1
    fi
    echo "==> Verified bundle tarball SHA-256 (${got_sha:0:12}...)."
  fi

  if tar -tzvf "$tar_path" | grep -q '^l'; then
    echo "Error: prebuilt archive contains symlinks; refusing to extract." >&2
    exit 1
  fi

  tar -xzf "$tar_path" -C "$tmp_dir"
  local bundle_root=""
  for cand in "$tmp_dir"/xe-serve-*-linux-x86_64; do
    if [ -d "$cand" ]; then
      bundle_root="$cand"
      break
    fi
  done
  if [ -z "$bundle_root" ] || [ ! -f "${bundle_root}/SHA256SUMS" ]; then
    echo "Error: invalid prebuilt bundle layout (missing top-level xe-serve-*-linux-x86_64/SHA256SUMS)." >&2
    exit 1
  fi

  echo "==> Verifying internal SHA256SUMS manifest and all 93 Xe2 kernel binaries..."
  (cd "$bundle_root" && sha256sum -c SHA256SUMS >/dev/null)
  for req_file in bin/xe-serve LICENSE NOTICE; do
    if [ ! -f "${bundle_root}/${req_file}" ]; then
      echo "Error: prebuilt bundle is missing required file: ${req_file}" >&2
      exit 1
    fi
  done
  local lacking
  lacking="$(missing_kernel "${bundle_root}/kernels")"
  if [ -n "$lacking" ]; then
    echo "Error: prebuilt bundle is missing compiled binaries for kernel module '${lacking}'." >&2
    exit 1
  fi

  mkdir -p "${PREBUILT_PREFIX}/bin" "${PREBUILT_PREFIX}/kernels" "$PREBUILT_BIN_DIR"
  install -m 0755 "${bundle_root}/bin/xe-serve" "${PREBUILT_PREFIX}/bin/xe-serve"
  local stem
  for stem in $KERNEL_STEMS; do
    install -m 0644 "${bundle_root}/kernels/${stem}.spv" "${PREBUILT_PREFIX}/kernels/${stem}.spv"
    install -m 0644 "${bundle_root}/kernels/${stem}_bmg_g21.bin" "${PREBUILT_PREFIX}/kernels/${stem}_bmg_g21.bin"
    install -m 0644 "${bundle_root}/kernels/${stem}_bmg_g31.bin" "${PREBUILT_PREFIX}/kernels/${stem}_bmg_g31.bin"
  done
  install -m 0644 "${bundle_root}/LICENSE" "${PREBUILT_PREFIX}/LICENSE"
  install -m 0644 "${bundle_root}/NOTICE" "${PREBUILT_PREFIX}/NOTICE"
  install -m 0644 "${bundle_root}/SHA256SUMS" "${PREBUILT_PREFIX}/SHA256SUMS"

  ln -sf "${PREBUILT_PREFIX}/bin/xe-serve" "${PREBUILT_BIN_DIR}/xe-serve"
  echo ""
  echo "==> Installed prebuilt xe-serve into ${PREBUILT_PREFIX}"
  echo "==> Symlinked ${PREBUILT_BIN_DIR}/xe-serve -> ${PREBUILT_PREFIX}/bin/xe-serve"

  echo ""
  echo "==> Verifying installed binary..."
  if "${PREBUILT_BIN_DIR}/xe-serve" --version 2>/dev/null; then
    if ! "${PREBUILT_BIN_DIR}/xe-serve" --list-devices 2>/dev/null; then
      echo "[Notice] GPU detection skipped (no accessible Intel GPU or libze_loader on this host)." >&2
    fi
  else
    echo "[Notice] Could not execute xe-serve --version (check that libze_loader.so is installed)." >&2
  fi

  echo ""
  echo "Ready! Run hardware auto-detection and get your 3-step recipe:"
  echo "  xe-serve quickstart"
  rm -rf "$tmp_dir" ${tmp_tar:+"$tmp_tar"}
  trap - RETURN
  exit 0
}

if [ "$PREBUILT" -eq 1 ]; then
  install_prebuilt
fi

echo "==> Checking build dependencies (cmake, g++, Level Zero headers/loader)..."
missing=()
command -v cmake >/dev/null 2>&1 || missing+=(cmake)
command -v g++   >/dev/null 2>&1 || missing+=(g++)

if ! has_level_zero_loader; then
  missing+=(libze1/level-zero)
fi
if [ ! -f /usr/include/level_zero/ze_api.h ] && [ ! -f /usr/local/include/level_zero/ze_api.h ]; then
  missing+=(libze-dev/level-zero-devel)
fi

if [ ${#missing[@]} -gt 0 ]; then
  echo "Missing dependencies: ${missing[*]}" >&2
  echo "" >&2
  echo "Install them with:" >&2
  echo "  Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y build-essential cmake libze1 libze-dev intel-opencl-icd libze-intel-gpu1" >&2
  echo "  Fedora:        sudo dnf install -y gcc-c++ cmake oneapi-level-zero oneapi-level-zero-devel intel-compute-runtime" >&2
  echo "  Arch:          sudo pacman -S base-devel cmake level-zero-loader level-zero-headers intel-compute-runtime" >&2
  exit 1
fi

if [ -e /dev/dri/renderD128 ] && [ ! -r /dev/dri/renderD128 ]; then
  echo "[WARNING] /dev/dri/renderD128 is not readable by $(whoami)." >&2
  echo "          Run: sudo usermod -aG render,video $USER && newgrp render" >&2
fi

echo "==> Checking Xe2 kernel binaries (AOT bmg_g21 + bmg_g31 + portable SPIR-V)..."
need_kernels=0
if [ -n "$(missing_kernel)" ]; then
  need_kernels=1
fi
# Every kernel source, plus the shared GLM prefill bodies that glm5_next_ops.cl includes.
required_sources=()
for source in kernels/*.cl kernels/glm5_next_ops_prefill.h; do
  stem="${source##*/}"
  [[ " $OPTIONAL_KERNEL_STEMS " == *" ${stem%.cl} "* ]] || required_sources+=("$source")
done
SRC_SHA="v0.16.1-abi1:$(cat "${required_sources[@]}" kernels/build_all.sh | sha256sum | awk '{print $1}')"
if [ "$need_kernels" -eq 0 ]; then
  stamp_src="$(cat kernels/.src_sha256 2>/dev/null || true)"
  if [ "$stamp_src" != "$SRC_SHA" ]; then
    need_kernels=1
  fi
fi

download_kernels() {
  if [ -z "$KERNELS_SHA256" ]; then
    echo "Error: No compatible prebuilt kernel pack is pinned for this checkout." >&2
    echo "Install intel-ocloc (and python3) and rebuild kernels locally via:" >&2
    echo "  bash kernels/build_all.sh" >&2
    exit 1
  fi
  local pack_ver="${KERNEL_PACK_VERSION:-$XE_SERVE_VERSION}"
  local tarball="xe-serve-kernels-${pack_ver}.tar.gz"
  local url="https://github.com/SergiioB/xe-serve/releases/download/${pack_ver}/${tarball}"
  if ! command -v curl >/dev/null 2>&1; then
    echo "Error: curl not found and local ocloc build unavailable. Download ${url} into kernels/." >&2
    exit 1
  fi
  local tmp_tar tmp_dir
  tmp_tar="$(mktemp)"
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_tar" "$tmp_dir"' RETURN
  echo "==> Downloading SHA-256-verified kernel pack (${tarball})..."
  if ! curl -fL "$url" -o "$tmp_tar"; then
    echo "Error: failed to download ${url}." >&2
    echo "Rebuild kernels locally via: bash kernels/build_all.sh" >&2
    echo "This requires intel-ocloc (and python3)." >&2
    exit 1
  fi
  local got_sha
  got_sha="$(sha256sum "$tmp_tar" | awk '{print $1}')"
  if [ "$got_sha" != "$KERNELS_SHA256" ]; then
    echo "Error: SHA-256 mismatch for ${tarball} (got ${got_sha}, expected ${KERNELS_SHA256})" >&2
    exit 1
  fi
  tar -xzf "$tmp_tar" -C "$tmp_dir"
  local lacking
  lacking="$(missing_kernel "$tmp_dir")"
  if [ -n "$lacking" ]; then
    echo "Error: kernel pack ${pack_ver} has no binaries for module '${lacking}', which this checkout needs." >&2
    echo "Rebuild kernels locally via: bash kernels/build_all.sh (requires intel-ocloc and python3)." >&2
    exit 1
  fi
  local stem
  for stem in $KERNEL_STEMS; do
    cp -f "${tmp_dir}/${stem}.spv" "${tmp_dir}/${stem}_bmg_g21.bin" "${tmp_dir}/${stem}_bmg_g31.bin" kernels/
  done
  for stem in $OPTIONAL_KERNEL_STEMS; do
    if [ -f "${tmp_dir}/${stem}.spv" ] && [ -f "${tmp_dir}/${stem}_bmg_g21.bin" ] && [ -f "${tmp_dir}/${stem}_bmg_g31.bin" ]; then
      cp -f "${tmp_dir}/${stem}.spv" "${tmp_dir}/${stem}_bmg_g21.bin" "${tmp_dir}/${stem}_bmg_g31.bin" kernels/
    fi
  done
  echo "$SRC_SHA" > kernels/.src_sha256
  rm -rf "$tmp_tar" "$tmp_dir"
  trap - RETURN
}

if [ "$need_kernels" -eq 1 ]; then
  if command -v ocloc >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
    echo "==> Building all 35 required Xe2 kernel modules locally with ocloc (0-spill verified)..."
    if ONLY_STEMS="${KERNEL_STEMS// /,}" bash kernels/build_all.sh; then
      echo "$SRC_SHA" > kernels/.src_sha256
    else
      if [ -n "$KERNELS_SHA256" ]; then
        echo "[Notice] Local ocloc build failed (e.g. older ocloc without bmg_g31, or IGC 0-spill gate failure on some toolchains such as IGC 2.42.6); falling back to prebuilt kernel pack..." >&2
      fi
      download_kernels
    fi
  else
    download_kernels
  fi
else
  echo "    Found all 33 compiled kernel modules (bmg_g21 + bmg_g31 + SPIR-V) in kernels/."
fi

echo "==> Building xe-serve (Release)..."
cmake_gen_args=()
if command -v ninja >/dev/null 2>&1; then
  if [ -f build/CMakeCache.txt ] && ! grep -q '^CMAKE_GENERATOR:INTERNAL=Ninja$' build/CMakeCache.txt 2>/dev/null; then
    rm -rf build
  fi
  cmake_gen_args=(-G Ninja)
fi
cmake -B build "${cmake_gen_args[@]}" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build --parallel "$(nproc)"

echo ""
echo "==> Verifying binary and Intel GPU detection..."
./build/xe-serve --version
if ! ./build/xe-serve --list-devices; then
  echo "[Notice] GPU detection skipped (no accessible Intel GPU on this build host)." >&2
fi

if [ "$INSTALL_BIN" -eq 1 ]; then
  mkdir -p "$HOME/.local/bin"
  ln -sf "$(pwd)/build/xe-serve" "$HOME/.local/bin/xe-serve"
  echo ""
  echo "==> Symlinked $HOME/.local/bin/xe-serve -> $(pwd)/build/xe-serve"
fi

echo ""
echo "Ready! Start an OpenAI-compatible server with:"
echo "  ./build/xe-serve serve --model /path/to/your-xebit-model --port 8000"
