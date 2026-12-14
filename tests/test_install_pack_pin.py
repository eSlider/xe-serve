#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""The pinned kernel pack must be the pack this checkout is.

`install.sh` verifies the downloaded tarball against one SHA-256 and then extracts the 25 modules by
stem name. Three values in that block are hand-edited on every release and no gate reads them:

  KERNELS_SHA256      must be a full lowercase SHA-256, or `[ -z "$KERNELS_SHA256" ]` silently
                      disables the download path instead of failing the build.
  KERNEL_PACK_VERSION must equal XE_SERVE_VERSION, or the release URL 404s and the installer falls
                      back to a local ocloc build with a "[Notice]".
  SRC_SHA             prefixes the stamp kernels/.src_sha256 with a literal version+abi string that
                      no other file agrees with.

No GPU, no network, no ocloc.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
inst = (ROOT / "install.sh").read_text()
version_hpp = (ROOT / "src/version.hpp").read_text()
cmake = (ROOT / "CMakeLists.txt").read_text()

failures = []


def check(ok, what):
    print(("[PASS] " if ok else "[FAIL] ") + what)
    if not ok:
        failures.append(what)


def field(name):
    m = re.search(r'^%s="([^"]*)"' % name, inst, re.M)
    if not m:
        print(f"[FAIL] install.sh has no {name}=")
        failures.append(name)
        return ""
    return m.group(1)


version = field("XE_SERVE_VERSION").lstrip("v")
pack = field("KERNEL_PACK_VERSION").lstrip("v")
sha = field("KERNELS_SHA256")

# 1. The pin has to be a pin. An empty or truncated value turns the download path off.
check(re.fullmatch(r"[0-9a-f]{64}", sha) is not None,
      "KERNELS_SHA256 is one full lowercase SHA-256 (got %r)" % (sha[:16] + "..." if len(sha) > 16 else sha))
check(sha == sha.lower(), "KERNELS_SHA256 is lowercase, so the sha256sum comparison can match")

# 2. Pack version must belong to the same major.minor release line and not exceed XE_SERVE_VERSION:
#    minor/major bumps (e.g. 0.13.x -> 0.14.0) require a matching pack, while binary-only patch
#    releases (e.g. 0.14.1, like 0.8.1 and 0.11.1) may reuse their same-minor kernel pack (0.14.0).
def ver_tuple(s):
    core = s.split("-", 1)[0]
    parts = [int(p) for p in core.split(".")]
    return tuple(parts) if len(parts) == 3 else ()

def pre_num(s):
    if "-" not in s:
        return None
    m = re.search(r"-(rc|alpha|beta)\.(\d+)$", s)
    return (m.group(1), int(m.group(2))) if m else None

v_tup = ver_tuple(version)
p_tup = ver_tuple(pack)
v_pre = pre_num(version)
p_pre = pre_num(pack)
same_or_prior = (
    (pack == version)
    or (("-" not in pack) and p_tup <= v_tup)
    or (p_tup == v_tup and p_pre is not None and v_pre is not None and p_pre[0] == v_pre[0] and p_pre[1] <= v_pre[1])
)
check(bool(v_tup) and bool(p_tup) and p_tup[:2] == v_tup[:2] and same_or_prior,
      "KERNEL_PACK_VERSION (%s) is same major.minor and compatible with XE_SERVE_VERSION (%s)" % (pack, version))

# 3. Same version in the three files audit_static already ties together, re-checked here because the
#    tarball URL embeds it and a mismatch only shows up as a 404 at install time.
m_hpp = re.search(r'#define\s+XE_SERVE_VERSION\s+"v?([^"]+)"', version_hpp)
m_pack_hpp = re.search(r'#define\s+XE_SERVE_KERNEL_PACK_VERSION\s+"v?([^"]+)"', version_hpp)
m_cm = re.search(r"project\s*\(\s*xe_serve\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake)
check(m_hpp is not None and m_hpp.group(1) == version, "src/version.hpp matches install.sh")
check(m_pack_hpp is not None and m_pack_hpp.group(1) == pack, "src/version.hpp kernel pack matches install.sh")
check(m_cm is not None and m_cm.group(1) == version.split("-", 1)[0], "CMakeLists.txt matches install.sh core version")

# 4. The stamp string carries the kernel pack version, so binary-only patch upgrades reuse local
#    kernels cleanly while a new pack invalidates stale builds.
m_src = re.search(r'^SRC_SHA="v([0-9.]+(?:-[A-Za-z0-9.]+)?)-abi\d+:', inst, re.M)
check(m_src is not None and m_src.group(1) == pack,
      "SRC_SHA version prefix matches KERNEL_PACK_VERSION (got %s, want %s)" % (m_src.group(1) if m_src else "none", pack))

# 5. The tarball name and URL are derived from the pack version, not typed twice.
check('xe-serve-kernels-${pack_ver}.tar.gz' in inst, "tarball name is built from pack_ver")
check("/releases/download/${pack_ver}/" in inst, "release URL is built from pack_ver")
check(inst.count("${KERNEL_PACK_VERSION:-$XE_SERVE_VERSION}") == 1,
      "pack_ver falls back to XE_SERVE_VERSION when KERNEL_PACK_VERSION is unset")

print()
if failures:
    print("%d CHECK(S) FAILED" % len(failures))
    sys.exit(1)
print("ALL INSTALL PACK PIN CHECKS PASSED!")
