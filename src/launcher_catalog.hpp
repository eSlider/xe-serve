// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Recipe catalog for `xe-serve launcher`.
// Probes host RAM and model-disk storage, builds hardware-tailored v0.15.0 recipes
// (Qwen4-35B-A3B EXL3, DeepSeek-V4.1-Flash 1214 EXL3, Gemma-4 12B, Qwen3.8-27B, Llama-3.1 8B),
// detects which download parts are already on disk, turns validated UI overrides into a
// `serve` argv (no shell parsing), and serializes the whole state to JSON.
// Pure GPU-free header: every profile is unit-tested on CPU (tests/test_launcher_catalog_cpu.cpp).
// Speed hints carry real-sampling numbers and a provenance tag only (never greedy figures).

#include "json_mini.hpp"
#include "mem_summary.hpp"
#include "proto_common.hpp"
#include "quickstart_advisor.hpp"

#include <sys/statvfs.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace xe2::launcher {

namespace fs = std::filesystem;

// ---- Probing ----------------------------------------------------------------------------------

struct StorageProbe {
    double disk_free_gb = 0.0;
    std::string storage_kind = "unknown"; // "nvme", "ssd", "hdd", "unknown"
};

struct HostRam {
    double total_gb = 0.0;
    double avail_gb = 0.0;
};

inline HostRam probe_host_ram_gb(const char* meminfo_path = "/proc/meminfo") {
    const HostMemInfo mi = read_host_meminfo(meminfo_path);
    return {static_cast<double>(mi.total_bytes) / 1073741824.0,
            static_cast<double>(mi.available_bytes) / 1073741824.0};
}

namespace detail {

inline std::string read_first_line(const fs::path& p) {
    std::ifstream f(p);
    std::string line;
    if (f) std::getline(f, line);
    return line;
}

// /proc/mounts escapes space, tab, newline and backslash as \ooo octal.
inline std::string unescape_mount_field(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        auto octal = [&](size_t k) { return s[k] >= '0' && s[k] <= '7'; };
        if (s[i] == '\\' && i + 3 < s.size() && octal(i + 1) && octal(i + 2) && octal(i + 3)) {
            out.push_back(static_cast<char>((s[i + 1] - '0') * 64 + (s[i + 2] - '0') * 8 + (s[i + 3] - '0')));
            i += 3;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

// Nearest existing ancestor of `path`, canonicalized; empty on failure.
inline fs::path existing_ancestor(const std::string& path) {
    std::error_code ec;
    fs::path p = fs::absolute(fs::path(path.empty() ? "." : path), ec);
    if (ec) return {};
    while (!p.empty()) {
        if (fs::exists(p, ec)) {
            fs::path c = fs::canonical(p, ec);
            return ec ? p : c;
        }
        if (p == p.parent_path()) break;
        p = p.parent_path();
    }
    return {};
}

inline bool path_under(const std::string& path, const std::string& mount_point) {
    if (mount_point == "/") return true;
    if (path.compare(0, mount_point.size(), mount_point) != 0) return false;
    return path.size() == mount_point.size() || path[mount_point.size()] == '/';
}

} // namespace detail

// Backing device ("/dev/nvme0n1p2", "/dev/mapper/root", ...) of the mount holding `path`.
// Returns "" when no /dev-backed mount matches (tmpfs, zfs, overlay, unreadable /proc).
inline std::string mount_source_for_path(const std::string& path, const std::string& proc_mounts = "/proc/mounts") {
    const fs::path anc = detail::existing_ancestor(path);
    if (anc.empty()) return {};
    const std::string target = anc.string();
    std::ifstream f(proc_mounts);
    if (!f) return {};
    std::string line, best_dev, best_mp;
    while (std::getline(f, line)) {
        std::istringstream ls(line);
        std::string dev, mp;
        if (!(ls >> dev >> mp)) continue;
        mp = detail::unescape_mount_field(mp);
        dev = detail::unescape_mount_field(dev);
        if (!detail::path_under(target, mp)) continue;
        if (mp.size() >= best_mp.size()) { // later entries over the same point win (overmounts)
            best_mp = mp;
            best_dev = dev;
        }
    }
    return best_dev.rfind("/dev/", 0) == 0 ? best_dev : std::string();
}

// Classify a kernel block device name ("nvme0n1p2", "sda1", "dm-0") using a sysfs tree.
// Partitions resolve to their parent disk; device-mapper resolves through its first slave.
inline std::string classify_block_device(const std::string& name, const std::string& sys_root = "/sys", int depth = 0) {
    if (name.empty() || depth > 8) return "unknown";
    std::error_code ec;
    const fs::path cls = fs::path(sys_root) / "class" / "block" / name;
    std::string disk = name;
    if (fs::exists(cls / "partition", ec)) {
        const fs::path real = fs::canonical(cls, ec);
        if (!ec && !real.parent_path().filename().empty()) disk = real.parent_path().filename().string();
    }
    const fs::path slaves = fs::path(sys_root) / "block" / disk / "slaves";
    if (fs::is_directory(slaves, ec)) {
        for (const auto& e : fs::directory_iterator(slaves, ec)) {
            return classify_block_device(e.path().filename().string(), sys_root, depth + 1);
        }
    }
    if (disk.rfind("nvme", 0) == 0) return "nvme";
    const std::string rot = detail::read_first_line(fs::path(sys_root) / "block" / disk / "queue" / "rotational");
    if (rot == "0") return "ssd";
    if (rot == "1") return "hdd";
    return "unknown";
}

// Free space (GiB) via statvfs on the nearest existing ancestor, and the backing storage kind.
// Never throws: unreadable /proc or /sys yields storage_kind "unknown".
inline StorageProbe probe_storage(const std::string& path, const std::string& proc_mounts = "/proc/mounts",
                                  const std::string& sys_root = "/sys") {
    StorageProbe sp;
    const fs::path anc = detail::existing_ancestor(path);
    if (anc.empty()) return sp;
    struct statvfs st {};
    if (::statvfs(anc.c_str(), &st) == 0) {
        sp.disk_free_gb = static_cast<double>(st.f_bavail) * static_cast<double>(st.f_frsize) / 1073741824.0;
    }
    const std::string dev = mount_source_for_path(anc.string(), proc_mounts);
    if (dev.empty()) return sp;
    std::error_code ec;
    fs::path real = fs::canonical(fs::path(dev), ec); // /dev/mapper/x -> /dev/dm-N
    const std::string name = ec ? fs::path(dev).filename().string() : real.filename().string();
    sp.storage_kind = classify_block_device(name, sys_root);
    return sp;
}

// ---- Catalog data model -----------------------------------------------------------------------

struct HardwareState {
    std::vector<quickstart::DetectedGpu> devices; // may be empty when VRAM comes from overrides
    int gpus = 1;
    double per_gpu_vram_gb = 0.0;
    double host_ram_gb = 0.0;
    double host_ram_avail_gb = 0.0;
    StorageProbe storage;
};

struct DownloadPart {
    std::string id;
    std::string label;
    std::string repo;
    std::string revision;
    std::vector<std::string> exclude;
    std::vector<std::string> include; // non-empty: these exact files must exist for the part to count as installed
    std::string target_subdir;        // relative to models_dir
    double size_gb = 0.0;             // 0 = not published
    bool installed = false;
};

struct RecipeDefaults {
    int max_seq = 32768;
    std::string kv_quant;      // "" = recipe does not use --kv-quant
    int moe_host_gb = -1;      // -1 = recipe does not use --moe-host-gb
    std::string spec_mode = "none"; // "none", "mtp", "dflash", "dspark"
    int spec_k = 0;
    double compact_threshold = 0.85;
    std::string pp;            // "" or "auto"
    int tp = 1;
};

struct PathArg {
    std::string flag;
    std::string rel_path; // joined onto models_dir
};

struct Recipe {
    std::string id, family, name, subtitle, badge;
    bool recommended = false;
    bool fits = true;
    std::string fit_note;
    std::string storage_warning;
    double vram_gb = 0.0, ram_gb = 0.0, disk_gb = 0.0;
    std::string speed_hint, provenance;
    bool installed = false;
    std::vector<std::string> installed_parts, missing_parts;
    std::string model_subdir;               // relative to models_dir
    RecipeDefaults defaults;
    std::vector<std::string> kv_quant_options; // allowed --kv-quant overrides (empty: none)
    std::vector<PathArg> path_args;         // path flags other than --model and the drafter
    std::string spec_path;                  // drafter path for mtp (--mtp-weights) / dflash (--dflash), relative
    std::vector<std::string> fixed_args;    // flags without paths, emitted verbatim
    std::vector<DownloadPart> downloads;
    std::vector<std::string> notes;
};

struct LaunchOverrides {
    int max_seq = 0;
    int moe_host_gb = -1;
    std::string kv_quant;
    int spec_k = -1;
    double compact_threshold = -1.0;
    int port = 0;
    bool expose_lan = false;
};

// ---- Catalog builder --------------------------------------------------------------------------

namespace detail {

constexpr double kQ417Gib = 17.19, kQ365Gib = 15.33, kQ317Gib = 13.40;
constexpr double kPleLm4Gib = 9.54, kPleInt8Gib = 19.37;
constexpr double kDsEngramGib = 189.0, kDs225Gib = 148.0, kDs29Gib = 199.0;
constexpr double kDs225DiskNeed = 340.0, kDs29DiskNeed = 390.0;

inline std::string fmt_gib(double v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.1f", v);
    return b;
}

inline DownloadPart qwen4_model_part(const std::string& q) {
    const std::string rev = q == "3.17" ? "3.17bpw_h4_ng8" : q + "bpw_h5_ng8";
    const double sz = q == "4.17" ? kQ417Gib : q == "3.65" ? kQ365Gib : kQ317Gib;
    return {"model", "Qwen4-35B-A3B EXL3 " + q + " bpw", "turboderp/Qwen4-35B-A3B-exl3", rev,
            {"ngram_embedding.safetensors"}, {}, "Qwen4-35B-A3B-exl3-" + q, sz, false};
}

inline std::string storage_warning_for(const StorageProbe& sp, bool streams_from_disk) {
    if (!streams_from_disk) return {};
    if (sp.storage_kind == "ssd") {
        return "Model disk is a SATA/SAS SSD (~0.5 GB/s) instead of NVMe (3+ GB/s). Cold experts and the Engram "
               "table stream from this disk, so expect slower first tokens and lower decode. Keep as much as possible "
               "in VRAM + RAM (raise --moe-host-gb), use 2.25 bpw, or run Qwen4-35B-A3B if SATA is the only disk.";
    }
    if (sp.storage_kind == "hdd") {
        return "Model disk is a rotational HDD (~0.1-0.2 GB/s, high seek latency). Cold expert and Engram reads will "
               "stall decode badly. Move the model to NVMe, or run Qwen4-35B-A3B instead.";
    }
    return {};
}

struct Qwen4Plan {
    std::string quant;
    int host_gb = -1;      // -1: fully resident, no expert cache
    std::string spec_mode; // mtp / dflash
    int spec_k = 2;
    int max_seq = 131072;
    bool no_vision = true;
    std::vector<std::string> extra;
    std::string speed, prov;
};

} // namespace detail

// Qwen4-35B-A3B EXL3 recipe for one quant. `primary` marks the recommended card.
inline Recipe make_qwen4_recipe(const HardwareState& hw, const quickstart::SingleCardClass& card,
                                const detail::Qwen4Plan& plan, bool primary) {
    using namespace detail;
    Recipe r;
    const std::string qid = plan.quant == "4.17" ? "417" : plan.quant == "3.65" ? "365" : "317";
    r.id = "qwen4-35b-a3b-exl3-" + qid;
    r.family = "qwen4";
    r.name = "Qwen4-35B-A3B EXL3 " + plan.quant;
    r.badge = primary ? "Recommended" : "Alternative";
    r.recommended = primary;
    r.model_subdir = "Qwen4-35B-A3B-exl3-" + plan.quant;
    const double model_gib = plan.quant == "4.17" ? kQ417Gib : plan.quant == "3.65" ? kQ365Gib : kQ317Gib;

    // PLE table: LM4 on small hosts or when INT8 + pinned expert mirror + ~8 GiB OS headroom overflow RAM.
    const double pinned = plan.host_gb > 0 ? plan.host_gb : 0.0;
    const bool lm4 = hw.host_ram_gb <= 24.0 || pinned + kPleInt8Gib + 8.0 > hw.host_ram_gb;
    const std::string ple_file = lm4 ? "ngram_lm4_row128.bin" : "ngram_int8_row128.bin";
    const double ple_gib = lm4 ? kPleLm4Gib : kPleInt8Gib;

    r.downloads.push_back(qwen4_model_part(plan.quant));
    DownloadPart ple{"ple", "PLE n-gram table (" + std::string(lm4 ? "LM4" : "INT8") + ")",
                     "SergiioB/Qwen4-35B-A3B-PLE", "", {}, {ple_file}, "Qwen4-35B-A3B-PLE", ple_gib, false};
    if (plan.spec_mode == "mtp") {
        ple.label += " + 1207 MTP head";
        ple.include.push_back("qwen4_mtp_1207_xebit4.safetensors");
    }
    r.downloads.push_back(ple);
    r.path_args.push_back({"--ngram-table", "Qwen4-35B-A3B-PLE/" + ple_file});

    r.defaults.spec_mode = plan.spec_mode;
    r.defaults.spec_k = plan.spec_k;
    if (plan.spec_mode == "mtp") {
        r.spec_path = "Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors";
    } else if (plan.spec_mode == "dflash") {
        r.spec_path = "Glimpse-Qwen4-35B-A3B";
        r.downloads.push_back({"drafter", "Glimpse v1 drafter", "SergiioB/Glimpse-Qwen4-35B-A3B", "", {}, {},
                               "Glimpse-Qwen4-35B-A3B", 0.75, false});
    }

    r.defaults.max_seq = plan.max_seq;
    r.defaults.kv_quant = "int8";
    r.kv_quant_options = {"bf16", "int8", "int4", "k8v4", "manifold_2b", "manifold_3b", "manifold_4b", "manifold_5b"};
    r.defaults.tp = hw.gpus >= 2 ? 2 : 1;
    if (r.defaults.tp == 2) r.fixed_args = {"--tp", "2", "--tp-collective-dtype", "int8"};
    if (plan.host_gb >= 0) {
        r.defaults.moe_host_gb = plan.host_gb;
        r.fixed_args.insert(r.fixed_args.end(), {"--moe-cache-slots", "auto"});
        r.path_args.push_back({"--moe-hot-profile", "qwen4_exl3_" + qid + ".xeh1"});
    }
    r.fixed_args.insert(r.fixed_args.end(), plan.extra.begin(), plan.extra.end());
    if (plan.no_vision) r.fixed_args.push_back("--no-vision");

    const double per_gpu_model = r.defaults.tp == 2 ? model_gib / 2.0 : model_gib;
    r.vram_gb = plan.host_gb >= 0 ? std::min(per_gpu_model, std::max(0.0, hw.per_gpu_vram_gb - 0.8)) : per_gpu_model;
    r.ram_gb = ple_gib + pinned;
    for (const auto& d : r.downloads) r.disk_gb += d.size_gb;

    std::ostringstream sub;
    sub << card.card_name;
    if (hw.gpus >= 2) sub << " x" << hw.gpus << " (--tp 2)";
    sub << " · " << (plan.spec_mode == "dflash" ? "Glimpse v1 DFlash-" : "1207 MTP-K") << plan.spec_k << " · "
        << (plan.max_seq >= 1048576 ? "1M" : std::to_string(plan.max_seq / 1024) + "K") << " ctx";
    r.subtitle = sub.str();
    r.speed_hint = plan.speed;
    r.provenance = plan.prov;

    r.fits = true;
    if (plan.host_gb < 0 && per_gpu_model + 1.5 > hw.per_gpu_vram_gb) {
        r.fits = false;
        r.fit_note = "Weights (" + fmt_gib(per_gpu_model) + " GiB/GPU) do not fit " + fmt_gib(hw.per_gpu_vram_gb) +
                     " GiB VRAM fully resident.";
    } else if (plan.host_gb >= 0) {
        r.fit_note = "Streams VRAM -> " + std::to_string(plan.host_gb) + " GiB RAM -> NVMe (--moe-cache-slots auto).";
    } else {
        r.fit_note = "Fully resident in VRAM (" + fmt_gib(per_gpu_model) + " GiB/GPU).";
    }
    if (hw.storage.disk_free_gb > 0.0 && hw.storage.disk_free_gb < r.disk_gb + 2.0) {
        r.fits = false;
        r.fit_note += " Not enough free disk: needs ~" + fmt_gib(r.disk_gb) + " GiB, " + fmt_gib(hw.storage.disk_free_gb) + " GiB free.";
    }
    if (plan.host_gb >= 0) r.storage_warning = detail::storage_warning_for(hw.storage, plan.host_gb < 14);
    if (hw.gpus > 2) r.notes.push_back("--tp 2 uses two of your " + std::to_string(hw.gpus) + " cards; run a second server on the others.");
    if (card.id == "b580_12g" && plan.spec_mode == "mtp" && hw.gpus == 1)
        r.notes.push_back("B580: XE_HC_G32=0 restores ~5% MTP-K2 decode (#148, #151).");
    r.notes.push_back("--moe-hot-profile and the prefix cache warm up on first run; keep the display on the iGPU (#29).");
    return r;
}

inline std::vector<Recipe> build_qwen4_recipes(const HardwareState& hw, const quickstart::SingleCardClass& card) {
    using detail::Qwen4Plan;
    const bool low_ram = hw.host_ram_gb <= 20.0;
    const int small_host = low_ram ? 4 : 14;
    std::vector<Recipe> out;
    if (hw.gpus >= 2) {
        if (card.id == "b570_10g" || card.id == "b580_12g") {
            out.push_back(make_qwen4_recipe(hw, card, {"3.65", -1, "mtp", 3, 131072, true, {},
                "139.41 serial · 183.02 MTP-K3 · 8,489 19K prefill (EXL3 3.65, --tp 2)", "Native 2x B580 #164"}, true));
        } else if (card.id == "b70_32g") {
            out.push_back(make_qwen4_recipe(hw, card, {"4.17", -1, "dflash", 7, 262144, false, {},
                "148.97 serial · 241.31 MTP-K2 · 374.9 Glimpse v1 · 15,502 32K prefill", "Native 2x B70"}, true));
        } else if (card.id == "b60_24g") {
            out.push_back(make_qwen4_recipe(hw, card, {"4.17", -1, "mtp", 2, 262144, true, {},
                "XeBit6.1 --tp 2: 137.3 serial · 217.0 DFlash-7 at 256K (EXL3 on 2x B60 not yet measured)",
                "Native 2x B60 #132"}, true));
        } else {
            out.push_back(make_qwen4_recipe(hw, card, {"4.17", -1, "mtp", 2, 131072, true, {},
                "Not yet measured on 2x Pro B50", "Fit-derived"}, true));
        }
        return out;
    }
    if (card.id == "b570_10g") {
        out.push_back(make_qwen4_recipe(hw, card, {"3.65", small_host, "mtp", 2, 32768, true, {},
            "EXL3 3.65: 88.12 serial · 101.89 MTP-K2 (9.2 GiB cap, host 14); native B570 untested",
            "VRAM-cap sim on B70"}, true));
        out.push_back(make_qwen4_recipe(hw, card, {"3.17", small_host, "mtp", 2, 32768, true, {},
            "EXL3 3.17: 94.18 serial · 123.66 MTP-K2 (9.2 GiB cap, host 14); native B570 untested",
            "VRAM-cap sim on B70"}, false));
    } else if (card.id == "b580_12g") {
        out.push_back(make_qwen4_recipe(hw, card, {"3.65", small_host, "mtp", 2, low_ram ? 32768 : 131072, true, {},
            low_ram ? "16 GB RAM PC, 32K: EXL3 44.13 tok/s with NVMe tier (15.0 GiB cap)"
                    : "EXL3 3.65: 83.0 serial · 108-120 MTP-K2/K3 + Vision (display attached)",
            low_ram ? "VRAM-cap sim on B70" : "Native B580 #151"}, true));
        out.push_back(make_qwen4_recipe(hw, card, {"3.17", small_host, "mtp", 2, low_ram ? 32768 : 131072, true, {},
            "EXL3 3.17: 85.7 serial · 107.1 MTP-K2 (114.8 with XE_HC_G32=0)", "Native B580 #148"}, false));
    } else if (card.id == "b50_16g") {
        if (low_ram) {
            out.push_back(make_qwen4_recipe(hw, card, {"3.65", 4, "mtp", 2, 32768, true, {},
                "16 GB RAM PC, 32K: EXL3 44.13 tok/s with NVMe tier (15.0 GiB cap)", "VRAM-cap sim on B70"}, true));
        } else {
            out.push_back(make_qwen4_recipe(hw, card, {"4.17", 16, "mtp", 2, 131072, true, {},
                "EXL3 4.17 host 16: 92.97 serial · 123.49 MTP-K2 (15.0 GiB cap)", "VRAM-cap sim on B70"}, true));
            out.push_back(make_qwen4_recipe(hw, card, {"3.65", 14, "mtp", 2, 131072, true, {},
                "EXL3 3.65 host 14: 89.63 serial · 115.65 MTP-K2 (15.0 GiB cap)", "VRAM-cap sim on B70"}, false));
        }
    } else if (card.id == "b60_24g") {
        out.push_back(make_qwen4_recipe(hw, card, {"4.17", -1, "mtp", 3, 131072, true,
            {"--max-concurrent", "4", "--prefill-layer-slice", "2"},
            "EXL3 4.17: 94.48 serial · 132.36 MTP · 5,250 19K prefill", "Native B60 #162"}, true));
        out.push_back(make_qwen4_recipe(hw, card, {"3.65", -1, "mtp", 2, 131072, true,
            {"--max-concurrent", "4", "--prefill-layer-slice", "2"},
            "EXL3 3.65: 92.61 serial · 126.35 MTP-K2 · 6,495 9.5K prefill", "Native B60 #157"}, false));
    } else {
        out.push_back(make_qwen4_recipe(hw, card, {"4.17", -1, "dflash", 7, 262144, false,
            {"--max-concurrent", "4", "--prefill-layer-slice", "2"},
            "125.1 serial · 219.4 MTP-K2 · 298.2 DFlash-7 · 275.95 Glimpse v1 EN avg", "Native 1x B70"}, true));
    }
    return out;
}

inline Recipe make_deepseek_recipe(const HardwareState& hw, bool bpw29) {
    using namespace detail;
    Recipe r;
    r.family = "deepseek_v41";
    const double total_vram = hw.per_gpu_vram_gb * hw.gpus;
    const int host_gb = std::max(0, std::min(static_cast<int>(std::floor(hw.host_ram_gb - 24.0)), 128));
    if (bpw29) {
        r.id = "dsv41-1214-exl3-29";
        r.name = "DeepSeek-V4.1-Flash 1214 EXL3 2.9 bpw";
        r.model_subdir = "DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw";
        r.downloads.push_back({"model", "DeepSeek-V4.1-Flash 1214 EXL3 2.9 bpw (mul1)",
                               "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw", "", {}, {}, r.model_subdir, kDs29Gib, false});
        r.defaults.spec_mode = "dspark";
        r.defaults.spec_k = 5;
        r.disk_gb = kDs29Gib + kDsEngramGib;
        r.speed_hint = "Not yet measured on Arc (quality tier: 97.14% Top-1, KL 0.00985 vs source)";
        r.provenance = "Fit-derived";
        r.notes.push_back("This upload has no inline engram.* hash metadata: run python3 tools/dsv41_engram_meta.py once.");
    } else {
        r.id = "dsv41-1214-exl3-225";
        r.name = "DeepSeek-V4.1-Flash 1214 EXL3 2.25 bpw";
        r.model_subdir = "DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw";
        r.downloads.push_back({"model", "DeepSeek-V4.1-Flash 1214 EXL3 2.25 bpw (mul1)",
                               "joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw", "", {}, {}, r.model_subdir, kDs225Gib, false});
        // joaosump omits mtp.* weights: --dspark would fail, so speculative drafting stays off.
        r.defaults.spec_mode = "none";
        r.defaults.spec_k = 0;
        r.disk_gb = kDs225Gib + kDsEngramGib;
        r.speed_hint = "704-709 32K prefill · 20.54 sustained decode (128K, hot profile)";
        r.provenance = "Native 2x B70";
        r.notes.push_back("This upload has no mtp.* weights, so --dspark stays off.");
    }
    r.downloads.push_back({"engram", "Engram FP8 shards 47-48 (official 1214)", "deepseek-ai/DeepSeek-V4.1-Flash-1214", "",
                           {}, {"model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"},
                           "DeepSeek-V4.1-Flash-1214-engram", kDsEngramGib, false});
    r.path_args.push_back({"--engram-dir", "DeepSeek-V4.1-Flash-1214-engram"});
    r.path_args.push_back({"--moe-hot-profile", bpw29 ? "dsv41_1214_29.xeh1" : "dsv41_1214_225.xeh1"});
    if (hw.gpus >= 2) {
        r.defaults.pp = "auto";
        r.fixed_args = {"--pp", "auto", "--devices", "all"};
    }
    r.defaults.moe_host_gb = host_gb;
    r.defaults.kv_quant.clear();
    if (hw.gpus >= 2) r.defaults.max_seq = 131072;
    else r.defaults.max_seq = 32768;
    r.vram_gb = total_vram;
    r.ram_gb = host_gb;
    std::ostringstream sub;
    sub << "763B MoE · " << (hw.gpus >= 2 ? "--pp auto across " + std::to_string(hw.gpus) + " GPUs" : std::string("1 GPU"))
        << " · " << host_gb << " GiB RAM experts · Engram on disk";
    r.subtitle = sub.str();

    r.fits = true;
    if (total_vram < 30.0) {
        r.fits = false;
        r.fit_note = "Needs >= 32 GB total VRAM (1x B65/B70 or 2x B60).";
    } else {
        r.fit_note = "VRAM: backbone + hot experts · " + std::to_string(host_gb) +
                     " GiB RAM: warm · NVMe: cold + Engram (~" + fmt_gib(kDsEngramGib) + " GiB).";
    }
    if (hw.host_ram_gb < 48.0) r.fit_note += " Host RAM below 48 GB: heavier disk streaming.";
    const double need = bpw29 ? kDs29DiskNeed : kDs225DiskNeed;
    if (hw.storage.disk_free_gb > 0.0 && hw.storage.disk_free_gb < need) {
        r.fits = false;
        r.fit_note += " Not enough free disk: needs ~" + fmt_gib(need) + " GiB, " +
                      fmt_gib(hw.storage.disk_free_gb) + " GiB free.";
    }
    r.storage_warning = storage_warning_for(hw.storage, true);
    if (bpw29) {
        const bool big = total_vram + hw.host_ram_gb >= 192.0;
        r.recommended = r.fits && big;
        r.badge = r.recommended ? "Best quality" : "Needs more memory";
        if (!big) r.fit_note += " Best when VRAM + RAM >= 192 GB; prefer 2.25 bpw here.";
    } else {
        r.recommended = r.fits && hw.host_ram_gb >= 48.0 && hw.storage.storage_kind != "hdd";
        r.badge = r.recommended ? "Fastest 763B" : "Not recommended";
    }
    return r;
}

inline Recipe make_gemma_recipe(const HardwareState& hw) {
    Recipe r;
    r.id = "gemma4-12b-exl3";
    r.family = "gemma4";
    r.name = "Gemma-4 12B EXL3";
    r.subtitle = "Dense 12B · 32K ctx · fits every Battlemage card";
    r.badge = "Light";
    r.model_subdir = "gemma-4-12B-it-exl3";
    r.downloads.push_back({"model", "Gemma-4 12B EXL3 4.00 bpw (mul1)", "turboderp/gemma-4-12B-it-exl3", "4.00bpw_mul1",
                           {}, {}, r.model_subdir, 6.95, false});
    r.defaults.max_seq = 32768;
    r.fixed_args = {"--kv-dtype", "bf16-shared"};
    r.vram_gb = 8.82;
    r.ram_gb = 0.0;
    r.disk_gb = 6.95;
    r.speed_hint = "56.82 decode · 2,423 prefill at 4K";
    r.provenance = "Native 1x B70";
    r.fits = hw.per_gpu_vram_gb >= 9.0;
    r.fit_note = r.fits ? "8.82 GiB VRAM at 32K with --kv-dtype bf16-shared." : "Needs ~9 GiB of VRAM.";
    r.recommended = false;
    return r;
}

inline Recipe make_qwen38_recipe(const HardwareState& hw) {
    Recipe r;
    r.id = "qwen38-27b-exl3";
    r.family = "qwen3_hybrid";
    r.name = "Qwen3.8-27B EXL3";
    r.subtitle = "Dense 27B hybrid · single GPU";
    r.badge = "Dense";
    r.model_subdir = "Qwen3.8-27B-exl3";
    r.downloads.push_back({"model", "Qwen3.8-27B EXL3 4.00 bpw", "turboderp/Qwen3.8-27B-exl3", "", {}, {},
                           r.model_subdir, 15.0, false});
    r.defaults.kv_quant = "int8";
    r.kv_quant_options = {"bf16", "int8"};
    r.defaults.max_seq = hw.per_gpu_vram_gb >= 28.0 ? 262144 : 65536;
    r.vram_gb = 15.0;
    r.disk_gb = 15.0;
    r.speed_hint = "28.99 decode · 2,561 prefill at 4K (INT8 L2-Strip)";
    r.provenance = "Native 1x B70";
    r.fits = hw.per_gpu_vram_gb >= 20.0;
    r.fit_note = r.fits ? "~15 GiB weights on one GPU." :
        "Needs a 24-32 GB card: one GPU must hold ~15 GiB (--tp 2 / --pp are Qwen4 MoE only for this engine).";
    return r;
}

inline Recipe make_llama_recipe(const HardwareState& hw) {
    Recipe r;
    r.id = "llama31-8b-exl3";
    r.family = "llama";
    r.name = "Llama-3.1 8B EXL3";
    r.subtitle = "Dense 8B · fast starter";
    r.badge = "Starter";
    r.model_subdir = "Llama-3.1-8B-Instruct-exl3";
    r.defaults.kv_quant = "int8";
    r.kv_quant_options = {"bf16", "int8"};
    r.defaults.max_seq = 32768;
    r.vram_gb = 4.8;
    r.disk_gb = 4.8;
    r.speed_hint = "94.66 decode · 4,734 prefill at 4K (INT8 L2-Strip)";
    r.provenance = "Native 1x B70";
    r.fits = hw.per_gpu_vram_gb >= 6.0;
    r.fit_note = "No public mul1 upload: convert with exllamav3 (-b 4.0 -hb 6) into " + r.model_subdir +
                 " (docs/EXL3-CONVERSION-GUIDE.md). turboderp's 4.0bpw branch is legacy 3inst and is refused.";
    r.notes.push_back("Copy your converted folder into the models directory; the launcher detects it automatically.");
    return r;
}

// Marks download parts present under models_dir and fills installed / installed_parts / missing_parts.
inline void scan_installed(Recipe& recipe, const std::string& models_dir) {
    std::error_code ec;
    auto nonempty_file = [&](const fs::path& p) {
        return fs::is_regular_file(p, ec) && fs::file_size(p, ec) > 0 && !ec;
    };
    auto dir_has_weights = [&](const fs::path& dir) {
        if (!fs::is_directory(dir, ec)) return false;
        bool has_weights = false;
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            const std::string ext = e.path().extension().string();
            if ((ext == ".safetensors" || ext == ".bin") && nonempty_file(e.path())) has_weights = true;
        }
        const fs::path cfg = dir / "config.json";
        if (fs::exists(cfg, ec)) return has_weights && nonempty_file(cfg);
        return has_weights;
    };
    recipe.installed_parts.clear();
    recipe.missing_parts.clear();
    const fs::path root(models_dir);
    for (auto& d : recipe.downloads) {
        const fs::path dir = root / d.target_subdir;
        if (!d.include.empty()) {
            d.installed = std::all_of(d.include.begin(), d.include.end(),
                                      [&](const std::string& f) { return nonempty_file(dir / f); });
        } else {
            d.installed = dir_has_weights(dir);
        }
        (d.installed ? recipe.installed_parts : recipe.missing_parts).push_back(d.id);
    }
    if (recipe.downloads.empty()) { // convert-it-yourself recipes: the model folder is the only part
        const bool ok = dir_has_weights(root / recipe.model_subdir);
        (ok ? recipe.installed_parts : recipe.missing_parts).push_back("model");
    }
    recipe.installed = recipe.missing_parts.empty();
    // Auto-detect transplanted mtp.* DSpark weights in installed DeepSeek-V4.1 checkpoints.
    if (recipe.family == "deepseek_v41" && recipe.defaults.spec_mode == "none" && recipe.installed) {
        const fs::path idx = root / recipe.model_subdir / "model.safetensors.index.json";
        std::ifstream f(idx);
        if (f) {
            std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            if (buf.find("\"mtp.") != std::string::npos) {
                recipe.defaults.spec_mode = "dspark";
                recipe.defaults.spec_k = 5;
                recipe.notes.clear();
                recipe.notes.push_back("Detected mtp.* drafter weights on disk: --dspark 5 enabled.");
            }
        }
    }
}

inline std::vector<Recipe> build_catalog(const HardwareState& hw, const std::string& models_dir, int serve_port,
                                         const std::string& serve_host) {
    (void)serve_port;
    (void)serve_host;
    uint32_t pci = hw.devices.empty() ? 0u : hw.devices.front().device_id;
    const quickstart::SingleCardClass card = quickstart::classify_single_card(hw.per_gpu_vram_gb, pci);
    std::vector<Recipe> out = build_qwen4_recipes(hw, card);
    out.push_back(make_deepseek_recipe(hw, false));
    out.push_back(make_deepseek_recipe(hw, true));
    out.push_back(make_gemma_recipe(hw));
    out.push_back(make_qwen38_recipe(hw));
    out.push_back(make_llama_recipe(hw));
    for (auto& r : out) {
        scan_installed(r, models_dir);
        if (r.family == "deepseek_v41" && r.installed && !r.fits) {
            const double total_vram = hw.per_gpu_vram_gb * hw.gpus;
            if (total_vram >= 30.0) {
                r.fits = true;
                const size_t pos = r.fit_note.find(" Not enough free disk:");
                if (pos != std::string::npos) r.fit_note.erase(pos);
                const bool bpw29 = r.id.find("29") != std::string::npos;
                if (bpw29) {
                    const bool big = total_vram + hw.host_ram_gb >= 192.0;
                    r.recommended = big;
                    r.badge = r.recommended ? "Best quality" : "Needs more memory";
                } else {
                    r.recommended = hw.host_ram_gb >= 48.0 && hw.storage.storage_kind != "hdd";
                    r.badge = r.recommended ? "Fastest 763B" : "Installed";
                }
            }
        }
        if (!r.fits) r.recommended = false;
    }
    return out;
}

// ---- argv builder -----------------------------------------------------------------------------

inline void validate_port(int port) {
    if (port < 1024 || port > 65535)
        throw std::invalid_argument("port must be in 1024..65535 (got " + std::to_string(port) + ")");
}

// Validates every override fail-closed and returns the argv after the binary name ("serve", ...).
inline std::vector<std::string> build_serve_argv(const Recipe& recipe, const LaunchOverrides& ov,
                                                 const std::string& models_dir, const std::string& serve_host,
                                                 int serve_port) {
    static const std::set<std::string> kKvQuants = {"bf16", "int8", "int4", "k8v4", "manifold_2b",
                                                     "manifold_3b", "manifold_4b", "manifold_5b"};
    RecipeDefaults d = recipe.defaults;
    if (ov.max_seq != 0) {
        if (ov.max_seq < 1024 || ov.max_seq > 1048576)
            throw std::invalid_argument("max_seq must be in 1024..1048576 (got " + std::to_string(ov.max_seq) + ")");
        d.max_seq = ov.max_seq;
    }
    if (ov.moe_host_gb != -1) {
        if (ov.moe_host_gb < 0 || ov.moe_host_gb > 1024)
            throw std::invalid_argument("moe_host_gb must be in 0..1024 (got " + std::to_string(ov.moe_host_gb) + ")");
        if (d.moe_host_gb < 0) throw std::invalid_argument("moe_host_gb does not apply to recipe " + recipe.id);
        d.moe_host_gb = ov.moe_host_gb;
    }
    if (!ov.kv_quant.empty()) {
        if (!kKvQuants.count(ov.kv_quant)) throw std::invalid_argument("unknown kv_quant '" + ov.kv_quant + "'");
        if (std::find(recipe.kv_quant_options.begin(), recipe.kv_quant_options.end(), ov.kv_quant) ==
            recipe.kv_quant_options.end())
            throw std::invalid_argument("kv_quant '" + ov.kv_quant + "' is not supported by recipe " + recipe.id);
        d.kv_quant = ov.kv_quant;
    }
    if (ov.spec_k != -1) {
        if (ov.spec_k < 0 || ov.spec_k > 16)
            throw std::invalid_argument("spec_k must be in 0..16 (got " + std::to_string(ov.spec_k) + ")");
        if (d.spec_mode == "none" && ov.spec_k > 0)
            throw std::invalid_argument("recipe " + recipe.id + " has no speculative drafter");
        if (d.spec_mode == "mtp" && ov.spec_k > 7) throw std::invalid_argument("MTP spec_k must be in 0..7");
        if (d.spec_mode == "dflash" && ov.spec_k > 15) throw std::invalid_argument("DFlash spec_k must be in 0..15");
        if (d.spec_mode == "dspark" && ov.spec_k > 5) throw std::invalid_argument("DSpark spec_k must be in 0..5");
        d.spec_k = ov.spec_k;
    }
    if (ov.compact_threshold != -1.0) {
        if (!(ov.compact_threshold >= 0.0 && ov.compact_threshold <= 1.0))
            throw std::invalid_argument("compact_threshold must be in [0, 1]");
        d.compact_threshold = ov.compact_threshold;
    }
    int port = serve_port;
    if (ov.port != 0) port = ov.port;
    validate_port(port);
    const std::string host = ov.expose_lan ? "0.0.0.0" : (serve_host.empty() ? "127.0.0.1" : serve_host);

    const fs::path root(models_dir);
    std::vector<std::string> a = {"serve", "--model", (root / recipe.model_subdir).string()};
    for (const auto& p : recipe.path_args) {
        a.push_back(p.flag);
        a.push_back((root / p.rel_path).string());
    }
    a.insert(a.end(), recipe.fixed_args.begin(), recipe.fixed_args.end());
    if (d.moe_host_gb >= 0) {
        a.push_back("--moe-host-gb");
        a.push_back(std::to_string(d.moe_host_gb));
    }
    if (d.spec_k > 0) {
        if (d.spec_mode == "mtp") {
            a.insert(a.end(), {"--mtp-weights", (root / recipe.spec_path).string(), "--mtp-k", std::to_string(d.spec_k)});
        } else if (d.spec_mode == "dflash") {
            a.insert(a.end(), {"--dflash", (root / recipe.spec_path).string(), "--dflash-k", std::to_string(d.spec_k)});
        } else if (d.spec_mode == "dspark") {
            a.insert(a.end(), {"--dspark", std::to_string(d.spec_k)});
        }
    }
    if (!d.kv_quant.empty()) a.insert(a.end(), {"--kv-quant", d.kv_quant});
    char ct[16];
    std::snprintf(ct, sizeof(ct), "%.2f", d.compact_threshold);
    a.insert(a.end(), {"--max-seq", std::to_string(d.max_seq), "--compact-threshold", ct, "--host", host, "--port",
                       std::to_string(port)});
    return a;
}

// POSIX single-quote an argument for display only (the launcher never runs a shell).
inline std::string shell_quote(const std::string& s) {
    if (!s.empty() && s.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-./:=,+@%") ==
                          std::string::npos)
        return s;
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    return out + "'";
}

inline std::string join_cmd(const std::string& bin, const std::vector<std::string>& args) {
    std::string out = bin;
    for (const auto& s : args) out += " " + shell_quote(s);
    return out;
}

inline std::string download_cmd(const DownloadPart& d, const std::string& models_dir) {
    std::vector<std::string> a = {"download", d.repo};
    if (!d.revision.empty()) a.insert(a.end(), {"--revision", d.revision});
    if (!d.include.empty()) {
        a.push_back("--include");
        a.insert(a.end(), d.include.begin(), d.include.end());
    }
    for (const auto& x : d.exclude) a.insert(a.end(), {"--exclude", x});
    a.insert(a.end(), {"--local-dir", (fs::path(models_dir) / d.target_subdir).string()});
    return join_cmd("hf", a);
}

// ---- JSON -------------------------------------------------------------------------------------

namespace detail {

inline JsonVal jnum(double v) {
    JsonVal j;
    j.type = JsonVal::Number;
    j.num = std::round(v * 100.0) / 100.0;
    return j;
}

inline JsonVal jstrs(const std::vector<std::string>& v) {
    JsonVal a = proto::jv_arr();
    for (const auto& s : v) a.arr.push_back(proto::jv_str(s));
    return a;
}

} // namespace detail

inline std::string catalog_state_to_json(const HardwareState& hw, const std::vector<Recipe>& recipes,
                                         const std::string& models_dir, const std::string& serve_host, int serve_port) {
    using detail::jnum;
    using detail::jstrs;
    using proto::jv_bool;
    using proto::jv_int;
    using proto::jv_str;
    const uint32_t pci = hw.devices.empty() ? 0u : hw.devices.front().device_id;
    const quickstart::SingleCardClass card = quickstart::classify_single_card(hw.per_gpu_vram_gb, pci);

    JsonVal root = proto::jv_obj();
    JsonVal h = proto::jv_obj();
    h.obj["gpus"] = jv_int(hw.gpus);
    h.obj["per_gpu_vram_gb"] = jnum(hw.per_gpu_vram_gb);
    h.obj["total_vram_gb"] = jnum(hw.per_gpu_vram_gb * hw.gpus);
    h.obj["card_label"] = jv_str((hw.gpus >= 2 ? std::to_string(hw.gpus) + "x " : std::string()) + card.card_name);
    h.obj["arch"] = jv_str(card.arch);
    h.obj["host_ram_gb"] = jnum(hw.host_ram_gb);
    h.obj["host_ram_avail_gb"] = jnum(hw.host_ram_avail_gb);
    h.obj["disk_free_gb"] = jnum(hw.storage.disk_free_gb);
    h.obj["storage_kind"] = jv_str(hw.storage.storage_kind);
    JsonVal devs = proto::jv_arr();
    for (size_t i = 0; i < hw.devices.size(); ++i) {
        const auto& d = hw.devices[i];
        JsonVal dj = proto::jv_obj();
        char pci_id[16];
        std::snprintf(pci_id, sizeof(pci_id), "0x%04X", static_cast<unsigned>(d.device_id));
        dj.obj["index"] = jv_int(static_cast<int64_t>(i));
        dj.obj["name"] = jv_str(d.name);
        dj.obj["vram_gb"] = jnum(static_cast<double>(d.vram_bytes) / 1073741824.0);
        dj.obj["arch"] = jv_str(d.arch_tag);
        dj.obj["pci_id"] = jv_str(pci_id);
        devs.arr.push_back(dj);
    }
    h.obj["devices"] = devs;
    root.obj["hardware"] = h;

    JsonVal recs = proto::jv_arr();
    for (const auto& r : recipes) {
        JsonVal j = proto::jv_obj();
        j.obj["id"] = jv_str(r.id);
        j.obj["family"] = jv_str(r.family);
        j.obj["name"] = jv_str(r.name);
        j.obj["subtitle"] = jv_str(r.subtitle);
        j.obj["badge"] = jv_str(r.badge);
        j.obj["recommended"] = jv_bool(r.recommended);
        j.obj["fits"] = jv_bool(r.fits);
        j.obj["fit_note"] = jv_str(r.fit_note);
        j.obj["storage_warning"] = jv_str(r.storage_warning);
        j.obj["vram_gb"] = jnum(r.vram_gb);
        j.obj["ram_gb"] = jnum(r.ram_gb);
        j.obj["disk_gb"] = jnum(r.disk_gb);
        j.obj["speed_hint"] = jv_str(r.speed_hint);
        j.obj["provenance"] = jv_str(r.provenance);
        j.obj["installed"] = jv_bool(r.installed);
        j.obj["installed_parts"] = jstrs(r.installed_parts);
        j.obj["missing_parts"] = jstrs(r.missing_parts);
        j.obj["model_dir"] = jv_str((fs::path(models_dir) / r.model_subdir).string());
        const std::vector<std::string> args = build_serve_argv(r, {}, models_dir, serve_host, serve_port);
        j.obj["serve_args"] = jstrs(args);
        j.obj["serve_cmd"] = jv_str(join_cmd("xe-serve", args));
        JsonVal d = proto::jv_obj();
        d.obj["max_seq"] = jv_int(r.defaults.max_seq);
        d.obj["kv_quant"] = jv_str(r.defaults.kv_quant);
        d.obj["moe_host_gb"] = jv_int(r.defaults.moe_host_gb);
        d.obj["spec_mode"] = jv_str(r.defaults.spec_mode);
        d.obj["spec_k"] = jv_int(r.defaults.spec_k);
        d.obj["compact_threshold"] = jnum(r.defaults.compact_threshold);
        d.obj["pp"] = jv_str(r.defaults.pp);
        d.obj["tp"] = jv_int(r.defaults.tp);
        j.obj["defaults"] = d;
        j.obj["kv_quant_options"] = jstrs(r.kv_quant_options);
        JsonVal dls = proto::jv_arr();
        for (const auto& p : r.downloads) {
            JsonVal pj = proto::jv_obj();
            pj.obj["id"] = jv_str(p.id);
            pj.obj["label"] = jv_str(p.label);
            pj.obj["repo"] = jv_str(p.repo);
            pj.obj["revision"] = jv_str(p.revision);
            pj.obj["exclude"] = jstrs(p.exclude);
            pj.obj["include"] = jstrs(p.include);
            pj.obj["target_subdir"] = jv_str(p.target_subdir);
            pj.obj["size_gb"] = jnum(p.size_gb);
            pj.obj["installed"] = jv_bool(p.installed);
            pj.obj["cmd"] = jv_str(download_cmd(p, models_dir));
            dls.arr.push_back(pj);
        }
        j.obj["downloads"] = dls;
        j.obj["notes"] = jstrs(r.notes);
        recs.arr.push_back(j);
    }
    root.obj["recipes"] = recs;

    const std::string port = std::to_string(serve_port);
    const std::string host = (serve_host.empty() || serve_host == "0.0.0.0") ? "127.0.0.1" : serve_host;
    JsonVal ag = proto::jv_obj();
    ag.obj["claude"] = jv_str("xe-serve agent claude --port " + port);
    ag.obj["codex"] = jv_str("xe-serve agent codex --port " + port);
    ag.obj["opencode"] = jv_str("xe-serve agent opencode --port " + port);
    ag.obj["pi"] = jv_str("xe-serve agent pi --port " + port);
    ag.obj["curl"] = jv_str("curl -s http://" + host + ":" + port +
                            "/v1/chat/completions -H 'Content-Type: application/json' "
                            "-d '{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":64}'");
    root.obj["agents"] = ag;
    return json_stringify(root);
}

} // namespace xe2::launcher
