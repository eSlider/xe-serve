#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Permanent static reliability & ABI gate for xe-serve.

Catches:
1. OpenCL macro self-shadowing UB (type var = (var);) after C preprocessing.
2. OpenCL kernel <-> C++ l0_.launch() argument count mismatches (per-file).
3. C++ -Wall -Wextra -Wuninitialized warnings across src/*.cpp.
4. install.sh bash syntax errors.
5. Private host paths or LAN addresses accidentally leaked into public files.
6. Async h2d(.data()) host-vector lifetimes.
7. Docker build context, LICENSE and NOTICE in the runtime image, kernel-file count and version parity.
8. Every tests/test_*.cpp and tests/test_*.py is run by CI (via tests/cpu_suites.py) or excluded with a reason.
9. SPDX license header on every tracked source file (fix: python3 tests/add_spdx_headers.py).
10. VER-019 _decode128 spill-coverage gate across kernels/build_all.sh and src/*.cpp.
11. xe-core v2 header contract: no vtable outside IDraftPipeline, no model/heavy includes, CPU suite.
"""
import ast
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import add_spdx_headers  # noqa: E402


def check_macro_self_shadowing():
    bad = []
    for path in sorted(glob.glob(f"{ROOT}/kernels/*.cl")):
        for extra in ([], ["-DXE_TARGET_DG2"]):
            r = subprocess.run(["gcc", "-E", "-P", "-x", "c", *extra, path], capture_output=True, text=True)
            hits = re.findall(
                r"\b(?:const\s+)?(?:int|uint|long|ulong|float|ushort|short|char|uchar|half|bool)\s+([A-Za-z_]\w*)\s*=\s*\(?\s*\1\s*\)?\s*[;,]",
                r.stdout,
            )
            if hits:
                bad.append((os.path.basename(path), hits))
    if bad:
        raise AssertionError(f"OpenCL macro self-shadowing detected: {bad}")
    print("[PASS] OpenCL preprocessed macro self-shadowing check (0 issues across all kernels/*.cl)")


def check_kernel_abi():
    k_sigs = {}
    cl_flags = {}
    for _stem, cl_file, opts, *_ in _parse_build_all_targets():
        defs = [tok for tok in opts.split() if tok.startswith("-D")]
        cl_flags.setdefault(cl_file, set()).add(tuple(defs))
    for path in sorted(glob.glob(f"{ROOT}/kernels/*.cl")):
        bn = os.path.basename(path)
        flag_sets = cl_flags.get(bn, {()})
        # DG2-only kernels live under #if defined(XE_TARGET_DG2); scan both
        # preprocessor views so literal lookups for acm_g10 validate too.
        views = set(flag_sets)
        for defs in flag_sets:
            views.add(tuple(defs) + ("-DXE_TARGET_DG2",))
        for defs in sorted(views):
            r = subprocess.run(["gcc", "-E", "-P", "-x", "c", *defs, path], capture_output=True, text=True)
            for m in re.finditer(r"\b(?:__)?kernel\s+void\s+([A-Za-z_]\w*)\s*\(([^)]*)\)", r.stdout):
                args = [a.strip() for a in m.group(2).split(",") if a.strip()]
                k_sigs[m.group(1)] = (bn, len(args))
    mismatches = []
    missing_literals = []
    checked = 0
    for path in sorted(glob.glob(f"{ROOT}/src/*.cpp") + glob.glob(f"{ROOT}/src/*.hpp")):
        bn = os.path.basename(path)
        txt = open(path).read()
        txt_nc = re.sub(r"//.*", "", txt)
        txt_nc = re.sub(r"/\*.*?\*/", "", txt_nc, flags=re.S)
        k_map = {}
        for m in re.finditer(r"(\w+(?:\[\w+\])?)\s*=\s*(?:l0_|rt_|rt|l0)(?:\.|->)(?:try_)?get_kernel\s*\([^,]+,\s*\"([^\"]+)\"", txt_nc):
            k_map[m.group(1)] = m.group(2)
        for m in re.finditer(r"\b(?:try_)?get_kernel\s*\([^,\n]+,\s*\"([A-Za-z0-9_]+)\"\s*\)", txt_nc):
            if m.group(1) not in k_sigs:
                ln = txt_nc[: m.start()].count("\n") + 1
                missing_literals.append((bn, ln, m.group(1)))
        for m in re.finditer(r"(?:l0_|rt_|rt|l0)(?:\.|->)launch\s*\(", txt_nc):
            pos, depth, cur, args = m.end(), 1, [], []
            while pos < len(txt_nc) and depth > 0:
                ch = txt_nc[pos]
                if ch in "([{":
                    depth += 1
                    cur.append(ch)
                elif ch in ")]}":
                    depth -= 1
                    if depth == 0:
                        args.append("".join(cur).strip())
                        break
                    cur.append(ch)
                elif ch == "," and depth == 1:
                    args.append("".join(cur).strip())
                    cur = []
                else:
                    cur.append(ch)
                pos += 1
            if len(args) >= 7:
                kh = args[0].strip()
                n_kargs = len(args) - 7
                km = re.fullmatch(r'K\("(\w+)"\)', kh)
                kname = km.group(1) if km else k_map.get(kh)
                if kname and kname in k_sigs:
                    checked += 1
                    kfn, exp_n = k_sigs[kname]
                    if n_kargs != exp_n:
                        ln = txt_nc[: m.start()].count("\n") + 1
                        mismatches.append((bn, ln, kh, kname, kfn, n_kargs, exp_n))
    if missing_literals:
        raise AssertionError(f"Literal get_kernel/try_get_kernel names not found in kernels/*.cl: {missing_literals}")
    if mismatches:
        raise AssertionError(f"Kernel ABI arg-count mismatches: {mismatches}")
    print(f"[PASS] OpenCL <-> C++ kernel ABI check ({checked} launches verified across {len(k_sigs)} kernels, 0 mismatches, 0 missing literal lookups)")


def strip_cpp_comments(txt):
    txt = re.sub(r"//.*", "", txt)
    return re.sub(r"/\*.*?\*/", "", txt, flags=re.S)


def _parse_build_all_targets():
    txt = open(os.path.join(ROOT, "kernels", "build_all.sh")).read()
    start = txt.index("TARGETS = [") + len("TARGETS = ")
    depth = 0
    end = None
    for i, ch in enumerate(txt[start:], start):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        raise AssertionError("Could not parse TARGETS table in kernels/build_all.sh")
    try:
        return ast.literal_eval(txt[start:end])
    except Exception as e:
        raise AssertionError(f"Could not literal-eval TARGETS in kernels/build_all.sh: {e}")


def _preprocessed_kernel_names(cl_path):
    r = subprocess.run(["gcc", "-E", "-P", "-x", "c", cl_path], capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"gcc preprocessing failed for {cl_path}: {r.stderr[-500:]}")
    return sorted(set(re.findall(r"\b(?:__)?kernel\s+void\s+([A-Za-z_]\w*)\s*\(", r.stdout)))


def check_decode128_spill_coverage():
    """VER-019: every built kernel must have spill coverage, and every kernel loaded from a
    filtered *_decode128 module in src/*.cpp must match that module's 128-GRF 0-spill prefix tuple."""
    targets = _parse_build_all_targets()
    check_all_files = {cl_file for _stem, cl_file, _opts, _n, check_all, _pref in targets if check_all}
    prefixes_by_stem = {
        stem: tuple(pref or ())
        for stem, _cl, _opts, _n, check_all, pref in targets
        if not check_all
    }
    preprocessed = {}
    bad = []
    for stem, cl_file, _opts, _expected_n, check_all, prefixes in targets:
        if check_all:
            continue
        if not prefixes:
            bad.append(f"{stem}: check_all=False without a prefix tuple")
            continue
        path = os.path.join(ROOT, "kernels", cl_file)
        if cl_file not in preprocessed:
            preprocessed[cl_file] = _preprocessed_kernel_names(path)
        if not any(any(k.startswith(p) for p in prefixes) for k in preprocessed[cl_file]):
            bad.append(f"{stem}: prefix tuple matches zero kernels in {cl_file}")
        if cl_file not in check_all_files:
            for kname in preprocessed[cl_file]:
                if not any(kname.startswith(p) for p in prefixes):
                    bad.append(f"{stem}:{cl_file}:{kname}: kernel has neither check_all=True nor _decode128 prefix coverage")

    # Parse every get_kernel(mod_var, "kname") whose mod_var was loaded from a *_decode128 stem
    dispatched_checked = 0
    for cpp in sorted(glob.glob(os.path.join(ROOT, "src", "*.cpp"))):
        txt = open(cpp).read()
        mod_to_stem = {}
        for m in re.finditer(r'(\w+)\s*=\s*[^;\n]*load_module\s*\([^;\n]*"([A-Za-z0-9_]+_decode128)"', txt):
            mod_to_stem[m.group(1)] = m.group(2)
        if not mod_to_stem:
            continue
        for m in re.finditer(r'get_kernel\s*\(\s*(\w+)\s*,\s*"([A-Za-z0-9_]+)"', txt):
            mod_var, kname = m.group(1), m.group(2)
            stem = mod_to_stem.get(mod_var)
            if not stem or stem not in prefixes_by_stem:
                continue
            dispatched_checked += 1
            if not any(kname.startswith(p) for p in prefixes_by_stem[stem]):
                bad.append(f"{os.path.basename(cpp)}:{stem}:{kname}: dispatched from _decode128 without prefix-tuple spill coverage")

    if bad:
        raise AssertionError(
            "VER-019 _decode128 spill-coverage hole(s):\n  " + "\n  ".join(bad[:80])
        )
    print(f"[PASS] VER-019 _decode128 spill-coverage gate ({len(prefixes_by_stem)} filtered builds, {dispatched_checked} dispatched _decode128 lookups covered)")


def check_cpp_warnings():
    r = subprocess.run(
        [os.environ.get("CXX") or "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wuninitialized",
         "-Wno-unused-parameter", "-Isrc", "-fsyntax-only", *sorted(glob.glob(f"{ROOT}/src/*.cpp"))],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    bad = [l for l in r.stdout.splitlines() if "warning:" in l or "error:" in l]
    if r.returncode != 0 or bad:
        raise AssertionError("C++ warnings/errors:\n" + "\n".join(bad[:30]))
    print("[PASS] C++ -Wall -Wextra -Wuninitialized check (0 warnings)")


def check_install_sh():
    r = subprocess.run(["bash", "-n", f"{ROOT}/install.sh"], capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"install.sh syntax error: {r.stderr}")
    print("[PASS] install.sh bash -n syntax check")


def check_privacy():
    private_leak = re.compile(
        r"samsung980|/data/sata"
        r"|(?<![\d.])(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|100\.\d{1,3}\.\d{1,3}\.\d{1,3})(?![\d.])",
        re.I,
    )
    agent_attribution = re.compile(
        r"\bopus(?:\s|_|-)?5(?:\.\d+)?\b"
        r"|\bsonnet(?:\s|_|-)?5(?:\.\d+)?\b"
        r"|\bswe(?:\s|_|-)?2(?:\.\d+)?\b"
        r"|\bgemini(?:\s|_|-)?4(?:\.\d+)?\b"
        r"|\bdevin\b"
        r"|\bt3(?:\s|_|-)?code\b",
        re.I,
    )
    public_model_name_exception = re.compile(r"\bglm(?:\s|_|-)?5\.3[\s-]*flash\b", re.I)
    internal_host_phrase = re.compile(r"\blab\s+host\b|\btest\s+host\b", re.I)
    checks = (
        ("private path/IP", private_leak),
        ("coding-agent attribution", agent_attribution),
        ("internal host wording", internal_host_phrase),
    )
    binary_exts = {
        ".bin", ".spv", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".safetensors", ".gguf",
        ".woff", ".woff2", ".zip", ".tar", ".gz",
    }

    r = subprocess.run(["git", "-C", ROOT, "ls-files"], capture_output=True, text=True)
    if r.returncode == 0:
        rels = [line for line in r.stdout.splitlines() if line]
    else:
        rels = []
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in {".git", "build"}]
            for filename in filenames:
                rels.append(os.path.relpath(os.path.join(dirpath, filename), ROOT))

    bad = []
    scanned = 0
    for rel in sorted(set(rels)):
        if rel == "tests/audit_static.py" or os.path.splitext(rel)[1].lower() in binary_exts:
            continue
        path = os.path.join(ROOT, rel)
        if not os.path.isfile(path):
            continue
        try:
            data = open(path, "rb").read()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        scanned += 1
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, rx in checks:
                scan_line = line
                if label == "coding-agent attribution":
                    scan_line = public_model_name_exception.sub("", scan_line)
                if rx.search(scan_line):
                    bad.append(f"{rel}:{lineno}: {label}: {line.strip()[:140]}")
    if bad:
        raise AssertionError("Public hygiene/privacy scan failures:\n  " + "\n  ".join(bad[:40]))
    print(f"[PASS] Public hygiene & privacy scan (0 leaks across {scanned} tracked text files)")


def check_h2d_lifetimes():
    bad = []
    for p in sorted(glob.glob(f"{ROOT}/src/*.cpp")):
        lines = open(p).read().splitlines()
        for i, l in enumerate(lines, 1):
            if "h2d(" in l and ".data()" in l:
                if "h2d-batch-synced" in l:
                    # Caller-owned snapshot batch upload: require a sync() within the next 60 lines before return.
                    tail = lines[i : min(len(lines), i + 60)]
                    if not any("sync()" in w for w in tail):
                        bad.append(f"{os.path.basename(p)}:{i}: {l.strip()}")
                    continue
                window = lines[i - 1 : min(len(lines), i + 8)]
                has_sync = False
                brace_before_sync = False
                for w in window[1:]:
                    if "sync()" in w:
                        has_sync = True
                        break
                    if w.strip().startswith("}"):
                        brace_before_sync = True
                        break
                if brace_before_sync or not has_sync:
                    bad.append(f"{os.path.basename(p)}:{i}: {l.strip()}")
    if bad:
        raise AssertionError("Unsynced async h2d(.data()) local-vector upload(s):\n  " + "\n  ".join(bad))
    print("[PASS] Async h2d(.data()) lifetime check (0 unsynced local-vector DMA uploads)")


def check_docker_and_release_parity():
    df_path = os.path.join(ROOT, "Dockerfile")
    inst_path = os.path.join(ROOT, "install.sh")
    cmake_path = os.path.join(ROOT, "CMakeLists.txt")
    ver_hpp = os.path.join(ROOT, "src", "version.hpp")
    df_txt = open(df_path).read()
    inst_txt = open(inst_path).read()
    cmake_txt = open(cmake_path).read()
    ver_txt = open(ver_hpp).read()

    # 1. Keep version pins aligned across src/version.hpp, CMakeLists.txt, and install.sh.
    #    CMake project(VERSION ...) accepts numeric MAJOR.MINOR.PATCH only, so pre-release suffixes
    #    (e.g. 0.15.0-rc.1) must match verbatim between version.hpp and install.sh and share CMake's core tuple.
    m_hpp = re.search(r'#define\s+XE_SERVE_VERSION\s+"([^"]+)"', ver_txt)
    m_cm = re.search(r"project\s*\(\s*xe_serve\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake_txt)
    m_in = re.search(r'^XE_SERVE_VERSION="v?([^"]+)"', inst_txt, re.M)
    if not (m_hpp and m_cm and m_in):
        raise AssertionError("Could not parse version strings in src/version.hpp, CMakeLists.txt, or install.sh")
    if not (m_hpp.group(1) == m_in.group(1) and m_hpp.group(1).split("-", 1)[0] == m_cm.group(1)):
        raise AssertionError(
            f"Version mismatch: version.hpp={m_hpp.group(1)}, CMakeLists.txt={m_cm.group(1)}, install.sh={m_in.group(1)}"
        )

    # 1b. The kernel pack the binary reports (--version, /v1/capabilities) is the one install.sh ships.
    for macro, var in (("XE_SERVE_KERNEL_PACK_VERSION", "KERNEL_PACK_VERSION"), ("XE_SERVE_KERNEL_PACK_SHA256", "KERNELS_SHA256")):
        m_macro = re.search(rf'#define\s+{macro}\s+"([^"]+)"', ver_txt)
        m_var = re.search(rf'^{var}="([^"]+)"', inst_txt, re.M)
        if not (m_macro and m_var):
            raise AssertionError(f"Could not parse {macro} in src/version.hpp or {var} in install.sh")
        if m_macro.group(1) != m_var.group(1):
            raise AssertionError(f"Kernel pack mismatch: version.hpp {macro}={m_macro.group(1)}, install.sh {var}={m_var.group(1)}")

    # 2. Keep Dockerfile kernel binary count gate aligned with 3 * len(KERNEL_STEMS) in install.sh.
    m_stems = re.search(r'^KERNEL_STEMS="([^"]+)"', inst_txt, re.M)
    m_cnt = re.search(r'test\s+"\$\{count\}"\s+-ge\s+(\d+)', df_txt)
    if not (m_stems and m_cnt):
        raise AssertionError("Could not parse KERNEL_STEMS in install.sh or kernel count check in Dockerfile")
    expected_files = 3 * len(m_stems.group(1).split())
    df_min = int(m_cnt.group(1))
    if df_min != expected_files:
        raise AssertionError(
            f"Dockerfile kernel file gate (-ge {df_min}) != 3 * KERNEL_STEMS ({expected_files}) in install.sh"
        )

    # 3. The runtime image must carry LICENSE and NOTICE (Apache-2.0 sections 4(a) and 4(d)).
    stages = df_txt.split("\nFROM ")
    runtime_stage = stages[-1] if len(stages) >= 2 else ""
    for name in ("LICENSE", "NOTICE"):
        if not os.path.isfile(os.path.join(ROOT, name)):
            raise AssertionError(f"{name} is missing from the repository root")
        if not re.search(r"^COPY\s+--from=builder\s+(?:\S+\s+)*/src/" + name + r"(\s|$)", runtime_stage, re.M):
            raise AssertionError(f"Dockerfile final stage does not COPY {name} from the builder")
        if not re.search(r"^COPY\s+(?!--from)[^\n]*\s" + name + r"\s", df_txt, re.M):
            raise AssertionError(f"Dockerfile builder stage does not COPY {name} into /src")

    # 4. Verify CMake configures with only the inputs available in the Docker builder stage.
    builder_stage = re.search(
        r"^FROM[ \t]+[^\n]+[ \t]+AS[ \t]+builder[ \t]*\n(.*?)(?=^FROM[ \t]|\Z)",
        df_txt, re.M | re.S | re.I,
    )
    if not builder_stage:
        raise AssertionError("No builder stage found in Dockerfile")
    builder_inputs = re.findall(r"--mount=type=bind,source=([^,\s]+)", builder_stage.group(1))
    for line in builder_stage.group(1).splitlines():
        s = line.strip()
        if s.startswith("COPY ") and "--from=" not in s:
            parts = [part for part in s.split()[1:] if not part.startswith("--")]
            if len(parts) >= 2:
                builder_inputs.extend(parts[:-1])
    if not builder_inputs:
        raise AssertionError("No source inputs found in Dockerfile builder stage")
    if shutil.which("cmake"):
        with tempfile.TemporaryDirectory(prefix="xe_docker_ctx_") as tmp:
            ctx = os.path.join(tmp, "src")
            bld = os.path.join(tmp, "build")
            os.makedirs(ctx)
            for item in dict.fromkeys(builder_inputs):
                src_p = os.path.join(ROOT, item)
                if not os.path.exists(src_p):
                    raise AssertionError(f"Dockerfile builder source missing from repo: {item}")
                os.symlink(src_p, os.path.join(ctx, os.path.basename(item)))
            r = subprocess.run(
                ["cmake", "-S", ctx, "-B", bld, "-DCMAKE_BUILD_TYPE=Release"],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise AssertionError(
                    "CMake configure failed inside minimal Dockerfile builder context (missing file or unguarded test target):\n"
                    + (r.stderr or r.stdout)[-1500:]
                )
    print(
        f"[PASS] Docker context, LICENSE/NOTICE in runtime image, kernel count ({expected_files} files), & version parity ({m_hpp.group(1)}) check"
    )


def check_tests_wired_into_ci():
    """A new tests/test_*.cpp or test_*.py must be added to tests/cpu_suites.py (SUITES, or EXCLUDED with a reason).

    CI runs the suites through `python3 tests/cpu_suites.py --group <g>`, so a suite that is listed there and a group
    that ci.yml calls are the whole chain. Tests that ci.yml names directly (the static gates) also count.
    """
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import cpu_suites

    ci = open(os.path.join(ROOT, ".github", "workflows", "ci.yml")).read()
    listed = {s.name: s for s in cpu_suites.SUITES}
    excluded = cpu_suites.EXCLUDED
    problems = []
    both = sorted(set(listed) & set(excluded))
    if both:
        problems.append("in both SUITES and EXCLUDED: " + ", ".join(both))
    files = {}
    for path in glob.glob(os.path.join(ROOT, "tests", "test_*")):
        stem, ext = os.path.splitext(os.path.basename(path))
        if ext in (".cpp", ".py"):
            files[stem] = ext
    for stem, ext in sorted(files.items()):
        if stem in listed:
            want = ".cpp" if listed[stem].kind == "cpp" else ".py"
            if ext != want:
                problems.append(f"{stem}{ext}: listed as kind {listed[stem].kind!r}")
        elif stem in excluded:
            if not excluded[stem].strip():
                problems.append(f"{stem}: EXCLUDED needs a reason")
        elif (stem + ext) not in ci:
            problems.append(
                f"tests/{stem}{ext} is not run by CI: add it to SUITES in tests/cpu_suites.py, or to EXCLUDED with the reason"
            )
    for name in sorted(set(listed) | set(excluded)):
        if name not in files:
            problems.append(f"tests/cpu_suites.py lists {name}, but tests/{name}.cpp|py does not exist")
    if "tests/cpu_suites.py" not in ci:
        problems.append(".github/workflows/ci.yml does not call tests/cpu_suites.py")
    for group in sorted({s.kind for s in cpu_suites.SUITES}):
        if f"--group {group}" not in ci:
            problems.append(f"ci.yml never runs `tests/cpu_suites.py --group {group}`")
    if problems:
        raise AssertionError("Test suites not wired into CI:\n  " + "\n  ".join(problems))
    known_failing = sorted(n for n, why in excluded.items() if why.startswith("KNOWN FAILING"))
    for n in known_failing:
        print(f"[WARN] {n} is excluded as KNOWN FAILING (tests/cpu_suites.py)")
    print(f"[PASS] CI wiring: {len(listed)} suites run by CI, {len(excluded)} excluded with a reason, {len(files)} test files")
def check_spdx_headers():
    missing = add_spdx_headers.missing_headers()
    if missing:
        raise AssertionError(
            "Source files without an SPDX-License-Identifier header (run python3 tests/add_spdx_headers.py):\n  "
            + "\n  ".join(missing[:40])
        )
    print(f"[PASS] SPDX license header check ({len(add_spdx_headers.tracked_sources())} tracked source files)")


XE_CORE_COLD_HEADERS = {"manifest_v2.hpp"}  # load-time only: may use std::string
XE_CORE_HOT_BANNED = re.compile(r"#include\s*<(?:string|iostream|mutex|unordered_map|functional)>")
XE_CORE_MODEL_IDENT = re.compile(r"\b(?:Q4\w*|Q3\w*|Qwen\w*|Gemma\w*|Inkling\w*|Llama\w*)\b")


def check_xe_core_contract():
    bad = []
    headers = sorted(glob.glob(f"{ROOT}/src/xe_core/*.hpp"))
    if not headers:
        raise AssertionError("src/xe_core/ has no headers (gate is blind)")
    if os.path.isdir(f"{ROOT}/src/core"):
        bad.append("src/core/ exists next to src/xe_core/: one xe-core directory only")
    for path in headers:
        bn = os.path.basename(path)
        raw = open(path).read()
        code = strip_cpp_comments(raw)
        if re.search(r'#include\s*"[^"]*_model\.hpp"', code):
            bad.append(f"xe_core/{bn}: includes a *_model.hpp (xe-core must not depend on an engine)")
        if bn != "draft_pipeline.hpp" and re.search(r"\bvirtual\b", code):
            bad.append(f"xe_core/{bn}: 'virtual' outside draft_pipeline.hpp")
        if bn not in XE_CORE_COLD_HEADERS and XE_CORE_HOT_BANNED.search(code):
            bad.append(f"xe_core/{bn}: hot header includes {XE_CORE_HOT_BANNED.search(code).group(0)}")
        if bn not in XE_CORE_COLD_HEADERS and "std::function" in code:
            bad.append(f"xe_core/{bn}: std::function in a hot header")
        ident = XE_CORE_MODEL_IDENT.search(code)
        if ident:
            bad.append(f"xe_core/{bn}: engine identifier '{ident.group(0)}' in xe-core")
    # Compile (-Werror, no optimisation so every vtable stays visible) and run the CPU suite, then
    # prove the only xe-core type with a vtable is IDraftPipeline.
    with tempfile.TemporaryDirectory(prefix="xe_core_gate_") as tmp:
        exe = os.path.join(tmp, "test_xe_core_cpu")
        r = subprocess.run(
            [os.environ.get("CXX") or "g++", "-std=c++20", "-O0", "-Wall", "-Wextra", "-Werror", f"-I{ROOT}/src",
             f"{ROOT}/tests/test_xe_core_cpu.cpp", "-o", exe],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise AssertionError("tests/test_xe_core_cpu.cpp failed to compile:\n" + (r.stderr or r.stdout)[-1500:])
        run = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        if run.returncode != 0:
            bad.append("tests/test_xe_core_cpu failed:\n" + (run.stdout + run.stderr)[-1500:])
        nm = subprocess.run(["nm", "-C", exe], capture_output=True, text=True)
        vtables = sorted(set(re.findall(r"vtable for (xe2::core::\w+)", nm.stdout)))
        if nm.returncode != 0 or "xe2::core::IDraftPipeline" not in vtables:
            bad.append("nm found no IDraftPipeline vtable: the vtable scan is blind")
        bad += [f"unexpected vtable in xe-core: {v}" for v in vtables if v != "xe2::core::IDraftPipeline"]
    if bad:
        raise AssertionError("xe-core contract violations:\n  " + "\n  ".join(bad))
    summary = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else ""
    print(f"[PASS] xe-core v2 contract ({len(headers)} headers, vtables: IDraftPipeline only; {summary})")


def check_doc_cli_flags_and_env():
    """Gate A+D: every --flag in documented xe-serve commands and XE_* env var in active docs must exist in code."""
    src_blob = ""
    for p in sorted(glob.glob(f"{ROOT}/src/*.cpp") + glob.glob(f"{ROOT}/src/*.hpp")):
        src_blob += open(p, errors="ignore").read() + "\n"
    cli_src = open(f"{ROOT}/src/cli_config.hpp").read() if os.path.exists(f"{ROOT}/src/cli_config.hpp") else ""
    known_flags = set(re.findall(r'==\s*"--([a-z0-9-]+)"', src_blob))
    known_flags |= set(re.findall(r'\{"--([a-z0-9-]+)"', src_blob))
    known_flags |= set(re.findall(r'"([a-z][a-z0-9-]+)"', cli_src))
    known_flags |= {"help", "version", "json", "vram-gb", "ram-gb", "gpus", "arch", "prebuilt"}

    doc_files = [f"{ROOT}/README.md", f"{ROOT}/AGENTS.md"] + sorted(glob.glob(f"{ROOT}/docs/*.md"))
    bad_flags = []
    total_uses = 0
    for f in doc_files:
        rel = os.path.relpath(f, ROOT)
        lines = open(f).read().splitlines()
        i = 0
        while i < len(lines):
            cmd, ln = lines[i], i + 1
            while cmd.rstrip().endswith("\\") and i + 1 < len(lines):
                i += 1
                cmd = cmd.rstrip()[:-1] + " " + lines[i]
            i += 1
            m = re.search(r'(?:^|[\s`(|;&/])xe-serve(?:\s|$)(.*)', cmd)
            if not m:
                continue
            prefix = cmd[:m.start()]
            if re.search(r'--bin\s+\S*$', prefix) or "xe_release_bench.py" in prefix:
                continue
            tail = re.split(r'\s(?:&&|\|\||;)\s|`', m.group(1))[0]
            for fl in re.findall(r'(?<![\w-])--([a-z0-9][a-z0-9-]*)', tail):
                total_uses += 1
                if fl not in known_flags:
                    bad_flags.append(f"{rel}:{ln}: unknown flag --{fl}")

    # Verify XE_* env vars mentioned in current public docs exist in src/ or tools/
    code_blob = ""
    for p in glob.glob(f"{ROOT}/src/*") + glob.glob(f"{ROOT}/src/*/*") + glob.glob(f"{ROOT}/tools/*.py") + glob.glob(f"{ROOT}/tools/*.sh"):
        if os.path.isfile(p):
            try:
                code_blob += open(p, errors="ignore").read() + "\n"
            except OSError:
                pass
    known_envs = set(re.findall(r'\b(XE_[A-Z0-9_]+)\b', code_blob))
    # Allow explicit documented placeholder/example patterns
    known_envs |= {"XE_SERVE_VERSION", "XE_PREFILL_TRACE"}
    active_docs = [f"{ROOT}/README.md", f"{ROOT}/AGENTS.md"]
    ver_m = re.search(r'XE_SERVE_VERSION\s+"([^"]+)"', open(f"{ROOT}/src/version.hpp").read())
    if ver_m:
        ug = f"{ROOT}/docs/AGENT-UPGRADE-v{ver_m.group(1)}.md"
        if os.path.exists(ug):
            active_docs.append(ug)
    bad_envs = []
    for f in active_docs:
        rel = os.path.relpath(f, ROOT)
        for ln, line in enumerate(open(f).read().splitlines(), 1):
            for ev in re.findall(r'\b(XE_[A-Z0-9_]{3,})\b', line):
                if ev.endswith("_"):
                    continue
                if ev not in known_envs:
                    bad_envs.append(f"{rel}:{ln}: unknown env var {ev}")

    if bad_flags or bad_envs:
        raise AssertionError(
            "Doc CLI/env parity failures:\n  " + "\n  ".join((bad_flags + bad_envs)[:40])
        )
    print(f"[PASS] Doc CLI flag & env var parity ({total_uses} flag uses across {len(doc_files)} docs, 0 unknown flags/envs)")


def check_release_claim_and_sha_hygiene():
    """Gate B+C: SHA parity across active release docs, no greedy headline tok/s, VRAM-cap provenance, bench version compare."""
    ver_src = open(f"{ROOT}/src/version.hpp").read()
    ver = re.search(r'XE_SERVE_VERSION\s+"([^"]+)"', ver_src).group(1)
    ver_core = ver.split("-", 1)[0]
    inst_src = open(f"{ROOT}/install.sh").read()
    sha_m = re.search(r'KERNELS_SHA256="([0-9a-f]{64})"', inst_src)
    assert sha_m, "install.sh missing KERNELS_SHA256"
    pack_sha = sha_m.group(1)

    bad = []
    # 1. Check kernel-pack SHA consistency in README, upgrade guide, and top CHANGELOG section
    changelog = open(f"{ROOT}/CHANGELOG.md").read()
    top_cl = changelog.split("\n## [")[1] if "\n## [" in changelog else changelog
    upgrade_doc = f"docs/AGENT-UPGRADE-v{ver_core}.md"
    sha_targets = [
        ("README.md", open(f"{ROOT}/README.md").read()),
        (upgrade_doc, open(f"{ROOT}/{upgrade_doc}").read() if os.path.exists(f"{ROOT}/{upgrade_doc}") else ""),
        ("docs/HARDWARE-SETUP-GUIDE.md", open(f"{ROOT}/docs/HARDWARE-SETUP-GUIDE.md").read() if os.path.exists(f"{ROOT}/docs/HARDWARE-SETUP-GUIDE.md") else ""),
        ("CHANGELOG.md (top release)", top_cl),
    ]
    for label, text in sha_targets:
        for found_sha in re.findall(r'xe-serve-kernels-v[0-9.]+[^\n]*?([0-9a-f]{64})|SHA-256[^`\n]*`([0-9a-f]{64})`', text):
            val = found_sha[0] or found_sha[1]
            if val and val != pack_sha:
                bad.append(f"{label}: stale kernel-pack SHA {val[:12]}... (expected {pack_sha[:12]}...)")

    # 1b. Verify backticked repo paths in active release docs actually exist on disk
    path_pat = re.compile(r'`((?:src|tools|tests|kernels|docs)/[A-Za-z0-9_./-]+)`')
    for label, text in [
        ("README.md", open(f"{ROOT}/README.md").read()),
        ("AGENTS.md", open(f"{ROOT}/AGENTS.md").read()),
        (upgrade_doc, open(f"{ROOT}/{upgrade_doc}").read() if os.path.exists(f"{ROOT}/{upgrade_doc}") else ""),
        ("CHANGELOG.md (top release)", top_cl),
    ]:
        for ln, line in enumerate(text.splitlines(), 1):
            for pm in path_pat.finditer(line):
                relp = pm.group(1)
                if any(c in relp for c in "*<>"):
                    continue
                fullp = os.path.join(ROOT, relp)
                if relp.endswith("/"):
                    if not os.path.isdir(fullp):
                        bad.append(f"{label}:{ln}: missing repo dir `{relp}`")
                elif not os.path.exists(fullp):
                    bad.append(f"{label}:{ln}: missing repo file `{relp}`")

    # 2. Check no greedy headline tok/s and explicit VRAM-cap sim labeling in active docs
    greedy_guard = re.compile(r'ndiff|parity|exact|NEVER|strictly|archival|retracted|fallback|verify', re.IGNORECASE)
    vram_cap_guard = re.compile(r'sim|simulation|capped[- ]B70|not native|fit-verified|fit-derived', re.IGNORECASE)
    hygiene_targets = [
        ("README.md", open(f"{ROOT}/README.md").read()),
        ("AGENTS.md", open(f"{ROOT}/AGENTS.md").read()),
        ("CHANGELOG.md (top release)", top_cl),
    ]
    if os.path.exists(f"{ROOT}/{upgrade_doc}"):
        hygiene_targets.append((upgrade_doc, open(f"{ROOT}/{upgrade_doc}").read()))
    for label, text in hygiene_targets:
        for ln, line in enumerate(text.splitlines(), 1):
            if "tok/s" in line and re.search(r'\b(greedy|--greedy|temp\s*=\s*0)\b', line, re.IGNORECASE):
                if not greedy_guard.search(line):
                    bad.append(f"{label}:{ln}: greedy tok/s headline without parity/NEVER guard: {line.strip()[:120]}")
            if re.search(r'\b(B570|B580|B50|B60)\b', line) and re.search(r'--vram-cap|\b11\.2\s*Gi?B?\b|\b9\.2\s*GiB\b|\b15\.0\s*GiB\b', line):
                if not vram_cap_guard.search(line):
                    bad.append(f"{label}:{ln}: VRAM-cap run missing explicit sim/capped-B70 provenance label: {line.strip()[:120]}")

    # 3. Verify xe_release_bench.py uses integer tuple version comparison (0.9.0 < 0.14.0)
    bench_py = f"{ROOT}/tools/xe_release_bench.py"
    if os.path.exists(bench_py):
        bench_src = open(bench_py).read()
        if 'version >= "0.' in bench_src:
            bad.append("tools/xe_release_bench.py: string version compare (use version_tuple)")
        import importlib.util
        spec = importlib.util.spec_from_file_location("_xe_release_bench_gate", bench_py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "version_tuple"):
            bad.append("tools/xe_release_bench.py: missing version_tuple helper")
        else:
            vt = mod.version_tuple
            if not (vt("0.9.0") < vt("0.13.0") < vt("0.14.0") and vt("v0.14.0") == (0, 14, 0)):
                bad.append("tools/xe_release_bench.py: version_tuple ordering failed for 0.9.0 < 0.13.0 < 0.14.0")

    if bad:
        raise AssertionError("Release claim & SHA hygiene failures:\n  " + "\n  ".join(bad[:30]))
    print(f"[PASS] Release claim, SHA parity ({pack_sha[:12]}...), VRAM-cap provenance & bench version gate")


def check_readme_hygiene():
    """Enforce concise, evergreen README.md & clean release onboarding structure (no changelog walls)."""
    readme_path = f"{ROOT}/README.md"
    text = open(readme_path).read()
    lines = text.splitlines()
    bad = []
    if len(lines) > 200:
        bad.append(f"README.md has {len(lines)} lines (max 200). Keep README concise and move details to CHANGELOG.md / docs/.")
    forbidden_headings = re.compile(
        r'^#{1,3}\s+(?:What\'?s\s+New|Release\s+Notes|Changelog|Reference\s+`?v\d+\.\d+)',
        re.IGNORECASE | re.MULTILINE,
    )
    for m in forbidden_headings.finditer(text):
        bad.append(f"README.md contains changelog/release-delta heading: {m.group(0)!r} (put release deltas in CHANGELOG.md)")
    top35 = "\n".join(lines[:35])
    top50 = "\n".join(lines[:50])
    if "docs/CASCADIA.md" not in top35:
        bad.append("README.md must keep the Cascadia multi-PC/Windows/AI-PC signpost within the first 35 lines")
    if not re.search(r'^##\s+Quick\s+Start\b', top50, re.IGNORECASE | re.MULTILINE):
        bad.append("README.md must place '## Quick Start' within the first 50 lines (never bury install/launch below walls of text)")
    for req_token, desc in [
        ("CHANGELOG.md", "CHANGELOG.md link"),
        ("xe-serve quickstart", "`xe-serve quickstart` command"),
        ("xe_release_bench.py report", "optional `xe_release_bench.py report` command"),
        ("native-hardware-benchmark.yml", "native hardware benchmark issue template link"),
        ("model-request.yml", "model support request issue template link"),
    ]:
        if req_token not in text:
            bad.append(f"README.md missing required onboarding element: {desc} ({req_token!r})")

    bench_tmpl = f"{ROOT}/.github/ISSUE_TEMPLATE/native-hardware-benchmark.yml"
    if os.path.exists(bench_tmpl):
        bt = open(bench_tmpl).read()
        m_title = re.search(r'^title:\s*(.+)$', bt, re.MULTILINE)
        if m_title and re.search(r'v\d+\.\d+\.\d+', m_title.group(1)):
            bad.append(f"native-hardware-benchmark.yml title hardcodes a release version ({m_title.group(1).strip()}); keep it version-agnostic (<version>)")

    cascadia_path = f"{ROOT}/docs/CASCADIA.md"
    if os.path.exists(cascadia_path):
        c_lines = open(cascadia_path).read().splitlines()
        if len(c_lines) > 90:
            bad.append(f"docs/CASCADIA.md has {len(c_lines)} lines (max 90). Keep it simple, direct, and free of bloat.")

    for lang_file in ("README.zh-CN.md", "README.ja.md"):
        lp = f"{ROOT}/{lang_file}"
        if not os.path.exists(lp):
            continue
        ltxt = open(lp).read()
        llines = ltxt.splitlines()
        if len(llines) > 200:
            bad.append(f"{lang_file} has {len(llines)} lines (max 200)")
        for m in forbidden_headings.finditer(ltxt):
            bad.append(f"{lang_file} contains changelog/release-delta heading: {m.group(0)!r}")
        for tok in ("README.md", "docs/CASCADIA.md", "./install.sh --install-bin", "xe-serve quickstart", "xe_release_bench.py report", "native-hardware-benchmark.yml", "model-request.yml", "CHANGELOG.md"):
            if tok not in ltxt:
                bad.append(f"{lang_file} drifted from README.md: missing {tok!r}")

    if bad:
        raise AssertionError("README & onboarding hygiene failures:\n  " + "\n  ".join(bad))
    print(f"[PASS] README.md, translations, CASCADIA.md & issue-template onboarding gate (README {len(lines)}/200 lines)")


def check_igc_dot_acc_sat_bug():
    """Block Intel IGC's miscompiled dot_acc_sat(..., (uchar4)(a, b, c, d), ...) pattern with non-uniform constants.

    On Intel Battlemage IGC, dot_acc_sat(val, (uchar4)(1, 1, 0, 0), acc) silently miscompiles byte-lane
    selection. Uniform constants like (uchar4)(1, 1, 1, 1) are safe; mixed constants must never appear
    in kernels/*.cl.
    """
    pat = re.compile(
        r"dot_acc_sat\s*\([^;]*?\(\s*u?char4\s*\)\s*\(\s*([^,)]+)\s*,\s*([^,)]+)\s*,\s*([^,)]+)\s*,\s*([^,)]+)\s*\)",
        re.S,
    )
    bad = []
    for cl_path in sorted(glob.glob(f"{ROOT}/kernels/*.cl")):
        txt = open(cl_path).read()
        for m in pat.finditer(txt):
            comps = [c.strip() for c in m.groups()]
            if len(set(comps)) > 1:
                line_no = txt.count("\n", 0, m.start()) + 1
                bad.append(f"{os.path.relpath(cl_path, ROOT)}:{line_no}: non-uniform uchar4 constant ({', '.join(comps)}) in dot_acc_sat")
    if bad:
        raise AssertionError("IGC dot_acc_sat miscompile hazard detected:\n  " + "\n  ".join(bad))
    print("[PASS] IGC dot_acc_sat non-uniform uchar4 hazard gate")


if __name__ == "__main__":
    check_macro_self_shadowing()
    check_kernel_abi()
    check_decode128_spill_coverage()
    check_cpp_warnings()
    check_install_sh()
    check_privacy()
    check_h2d_lifetimes()
    check_docker_and_release_parity()
    check_tests_wired_into_ci()
    check_spdx_headers()
    check_xe_core_contract()
    check_doc_cli_flags_and_env()
    check_release_claim_and_sha_hygiene()
    check_readme_hygiene()
    check_igc_dot_acc_sat_bug()
    print("ALL STATIC STABILITY GATES PASSED!")
