// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

// Portable Linux CPU Last-Level Cache (L3) & 3D V-Cache (X3D) topology detector.
// Reads /sys/devices/system/cpu/cpu0/cache/index* and /proc/cpuinfo (zero external deps,
// fail-safe fallback when sysfs is unavailable) to size L3-resident working sets:
//   - EXL3 parallel super-tile repack concurrency (fits 2 * expert_bytes per thread inside L3)
//   - Engram / PLE hot L3 front-cache capacity (~33% of LLC on >= 64 MiB X3D/large-L3 CPUs)

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace xe2 {

struct CpuCacheInfo {
    std::string model_name;
    bool is_x3d = false;
    uint64_t l3_bytes_per_llc = 0; // bytes in a single LLC / CCD domain (e.g. 96 MiB on 5700X3D)
    int l3_shared_cpus = 0;        // logical CPUs sharing that LLC (e.g. 16 on 5700X3D)
    int llc_count = 1;             // number of LLC domains detected (best-effort)

    bool has_large_l3() const noexcept {
        return is_x3d || l3_bytes_per_llc >= (64ull << 20);
    }

    // Optimal thread count for parallel EXL3 super-tile repacking so active threads'
    // (raw trellis + packed super-tile) working sets stay inside a single L3 LLC without
    // spilling to DRAM before DMA H2D.
    int recommended_exl3_repack_threads(size_t expert_bytes, int max_threads) const noexcept {
        const int cap = std::max(1, max_threads);
        if (l3_bytes_per_llc == 0 || expert_bytes == 0) return cap;
        const uint64_t ws_per_thread = std::max<uint64_t>(1ull << 20, (uint64_t)expert_bytes * 2ull);
        const uint64_t budget = (l3_bytes_per_llc * 85ull) / 100ull;
        int fit = (int)(budget / ws_per_thread);
        if (fit < 1) fit = 1;
        // Prefer physical-core count within one LLC when SMT is present (half of shared_cpus)
        const int llc_cores = l3_shared_cpus >= 2 ? std::max(1, l3_shared_cpus / 2) : cap;
        return std::max(1, std::min({cap, fit, llc_cores}));
    }

    // Power-of-2 row count for a direct-mapped L3-resident Engram/PLE front-cache (~33% of LLC)
    // on X3D / large-L3 CPUs (>= 64 MiB per LLC). Returns 0 on smaller L3 CPUs.
    size_t recommended_engram_l3_hot_rows(size_t entry_bytes) const noexcept {
        if (!has_large_l3() || entry_bytes == 0) return 0;
        const uint64_t target_bytes = l3_bytes_per_llc / 3ull; // ~32 MiB on 96 MiB 5700X3D
        const uint64_t max_rows = target_bytes / entry_bytes;
        size_t p2 = 1;
        while ((p2 << 1) <= max_rows && p2 < (1ull << 20)) p2 <<= 1;
        return p2 >= 1024 ? p2 : 0;
    }

    std::string summary() const {
        char buf[256];
        const double mib = (double)l3_bytes_per_llc / (1024.0 * 1024.0);
        if (l3_bytes_per_llc > 0) {
            std::snprintf(buf, sizeof(buf), "%s (%sL3=%.0f MiB x%d, %d threads/LLC)",
                          model_name.empty() ? "unknown CPU" : model_name.c_str(),
                          is_x3d ? "3D V-Cache X3D, " : "",
                          mib, std::max(1, llc_count), l3_shared_cpus);
        } else {
            std::snprintf(buf, sizeof(buf), "%s (L3 unknown)",
                          model_name.empty() ? "unknown CPU" : model_name.c_str());
        }
        return std::string(buf);
    }
};

namespace detail {

inline uint64_t parse_sysfs_cache_size(std::string_view raw) noexcept {
    while (!raw.empty() && std::isspace((unsigned char)raw.front())) raw.remove_prefix(1);
    while (!raw.empty() && std::isspace((unsigned char)raw.back())) raw.remove_suffix(1);
    if (raw.empty()) return 0;
    uint64_t mult = 1;
    char last = raw.back();
    if (last == 'K' || last == 'k') { mult = 1024ull; raw.remove_suffix(1); }
    else if (last == 'M' || last == 'm') { mult = 1024ull * 1024ull; raw.remove_suffix(1); }
    else if (last == 'G' || last == 'g') { mult = 1024ull * 1024ull * 1024ull; raw.remove_suffix(1); }
    uint64_t val = 0;
    for (char c : raw) {
        if (c < '0' || c > '9') return 0;
        val = val * 10ull + (uint64_t)(c - '0');
    }
    return val * mult;
}

inline int count_cpu_list(std::string_view raw) noexcept {
    int total = 0;
    size_t i = 0;
    while (i < raw.size()) {
        while (i < raw.size() && (std::isspace((unsigned char)raw[i]) || raw[i] == ',')) ++i;
        if (i >= raw.size()) break;
        int a = 0;
        bool has_a = false;
        while (i < raw.size() && std::isdigit((unsigned char)raw[i])) {
            a = a * 10 + (raw[i] - '0');
            has_a = true;
            ++i;
        }
        if (!has_a) break;
        if (i < raw.size() && raw[i] == '-') {
            ++i;
            int b = 0;
            bool has_b = false;
            while (i < raw.size() && std::isdigit((unsigned char)raw[i])) {
                b = b * 10 + (raw[i] - '0');
                has_b = true;
                ++i;
            }
            if (has_b && b >= a) total += (b - a + 1);
            else ++total;
        } else {
            ++total;
        }
    }
    return total;
}

inline bool is_x3d_model_name(std::string_view model, uint64_t l3_bytes_per_llc) noexcept {
    std::string up;
    up.reserve(model.size());
    for (char c : model) up.push_back((char)std::toupper((unsigned char)c));
    if (up.find("X3D") != std::string::npos || up.find("3D V-CACHE") != std::string::npos) return true;
    // AMD EPYC X-series / Ryzen X3D fallback when model string is virtualized but L3 >= 96 MiB on AMD
    if (up.find("AMD") != std::string::npos && l3_bytes_per_llc >= (96ull << 20)) return true;
    return false;
}

inline std::string read_small_text(const std::filesystem::path& p) {
    std::ifstream f(p);
    if (!f) return {};
    std::string line;
    std::getline(f, line);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t'))
        line.pop_back();
    return line;
}

} // namespace detail

inline CpuCacheInfo detect_cpu_cache_info_from(const std::string& sysfs_cpu_root,
                                               const std::string& proc_cpuinfo_path) {
    CpuCacheInfo info;
    // 1. Model name from /proc/cpuinfo
    {
        std::ifstream f(proc_cpuinfo_path);
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("model name", 0) == 0) {
                const size_t colon = line.find(':');
                if (colon != std::string::npos) {
                    size_t pos = colon + 1;
                    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
                    info.model_name = line.substr(pos);
                    while (!info.model_name.empty() &&
                           (info.model_name.back() == '\r' || info.model_name.back() == '\n' || info.model_name.back() == ' '))
                        info.model_name.pop_back();
                }
                break;
            }
        }
    }

    // 2. Scan cpu0/cache/index* for highest unified cache level (L3)
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path cdir = fs::path(sysfs_cpu_root) / "cpu0" / "cache";
    if (fs::exists(cdir, ec)) {
        int best_level = 0;
        for (const auto& ent : fs::directory_iterator(cdir, ec)) {
            const std::string name = ent.path().filename().string();
            if (name.rfind("index", 0) != 0) continue;
            const std::string lvl_s = detail::read_small_text(ent.path() / "level");
            const std::string sz_s = detail::read_small_text(ent.path() / "size");
            const std::string sh_s = detail::read_small_text(ent.path() / "shared_cpu_list");
            const int lvl = lvl_s.empty() ? 0 : std::atoi(lvl_s.c_str());
            const uint64_t sz = detail::parse_sysfs_cache_size(sz_s);
            if (lvl >= 3 && lvl >= best_level && sz > info.l3_bytes_per_llc) {
                best_level = lvl;
                info.l3_bytes_per_llc = sz;
                info.l3_shared_cpus = detail::count_cpu_list(sh_s);
            }
        }
    }

    // 3. Best-effort LLC count from total logical CPUs / l3_shared_cpus
    if (info.l3_shared_cpus > 0) {
        int total_cpus = 0;
        for (const auto& ent : fs::directory_iterator(sysfs_cpu_root, ec)) {
            const std::string name = ent.path().filename().string();
            if (name.size() > 3 && name.rfind("cpu", 0) == 0 && std::isdigit((unsigned char)name[3])) ++total_cpus;
        }
        if (total_cpus >= info.l3_shared_cpus)
            info.llc_count = std::max(1, (total_cpus + info.l3_shared_cpus - 1) / info.l3_shared_cpus);
    }

    info.is_x3d = detail::is_x3d_model_name(info.model_name, info.l3_bytes_per_llc);
    return info;
}

inline const CpuCacheInfo& cpu_cache_info() {
    static const CpuCacheInfo cached = detect_cpu_cache_info_from("/sys/devices/system/cpu", "/proc/cpuinfo");
    return cached;
}

} // namespace xe2
