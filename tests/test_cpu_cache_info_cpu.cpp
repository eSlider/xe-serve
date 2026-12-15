// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit tests for CpuCacheInfo (Linux sysfs L3 / 3D V-Cache X3D detection & sizing).

#include "cpu_cache_info.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

static void write_txt(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::trunc);
    f << s;
}

int main() {
    // 1. Unit tests for cache-size & cpu-list parsers
    assert(xe2::detail::parse_sysfs_cache_size("98304K") == (96ull << 20));
    assert(xe2::detail::parse_sysfs_cache_size("32768K\n") == (32ull << 20));
    assert(xe2::detail::parse_sysfs_cache_size("96M") == (96ull << 20));
    assert(xe2::detail::count_cpu_list("0-15") == 16);
    assert(xe2::detail::count_cpu_list("0,8") == 2);
    assert(xe2::detail::count_cpu_list("0-7,16-23") == 16);

    // 2. Simulated AMD Ryzen 7 5700X3D (96 MiB single-CCD L3, 16 logical threads)
    const fs::path root = fs::temp_directory_path() / "xe_test_cpu_cache_x3d";
    fs::remove_all(root);
    write_txt(root / "cpuinfo", "processor\t: 0\nmodel name\t: AMD Ryzen 7 5700X3D 8-Core Processor\n");
    write_txt(root / "sys" / "cpu0" / "cache" / "index0" / "level", "1\n");
    write_txt(root / "sys" / "cpu0" / "cache" / "index0" / "size", "32K\n");
    write_txt(root / "sys" / "cpu0" / "cache" / "index0" / "shared_cpu_list", "0,8\n");
    write_txt(root / "sys" / "cpu0" / "cache" / "index3" / "level", "3\n");
    write_txt(root / "sys" / "cpu0" / "cache" / "index3" / "size", "98304K\n");
    write_txt(root / "sys" / "cpu0" / "cache" / "index3" / "shared_cpu_list", "0-15\n");
    for (int i = 1; i < 16; ++i) fs::create_directories(root / "sys" / ("cpu" + std::to_string(i)));

    const auto x3d = xe2::detect_cpu_cache_info_from((root / "sys").string(), (root / "cpuinfo").string());
    assert(x3d.is_x3d);
    assert(x3d.has_large_l3());
    assert(x3d.l3_bytes_per_llc == (96ull << 20));
    assert(x3d.l3_shared_cpus == 16);
    assert(x3d.llc_count == 1);
    // 10.55 MiB (11,062,477 B) expert -> 22.12 MiB WS -> 85% of 96 MiB (81.6 MiB) -> 3 threads;
    // 8.44 MiB (8,847,360 B) expert -> 16.88 MiB WS -> 4 threads
    assert(x3d.recommended_exl3_repack_threads(11062477, 8) == 3);
    assert(x3d.recommended_exl3_repack_threads(8847360, 8) == 4);
    // Engram L3 front cache (~32 MiB): 272 B/entry -> 65536 or 131072 rows
    const size_t hot_rows = x3d.recommended_engram_l3_hot_rows(272);
    assert(hot_rows == 65536 || hot_rows == 131072);
    assert(x3d.summary().find("X3D") != std::string::npos);

    // 3. Simulated non-X3D 32 MiB L3 CPU -> no L3 Engram front-cache, 1 repack thread for 10.55 MiB expert
    const fs::path root2 = fs::temp_directory_path() / "xe_test_cpu_cache_std";
    fs::remove_all(root2);
    write_txt(root2 / "cpuinfo", "model name\t: AMD Ryzen 7 5700X 8-Core Processor\n");
    write_txt(root2 / "sys" / "cpu0" / "cache" / "index3" / "level", "3\n");
    write_txt(root2 / "sys" / "cpu0" / "cache" / "index3" / "size", "32768K\n");
    write_txt(root2 / "sys" / "cpu0" / "cache" / "index3" / "shared_cpu_list", "0-15\n");
    const auto std_cpu = xe2::detect_cpu_cache_info_from((root2 / "sys").string(), (root2 / "cpuinfo").string());
    assert(!std_cpu.is_x3d);
    assert(!std_cpu.has_large_l3());
    assert(std_cpu.recommended_exl3_repack_threads(10550000, 8) == 1);
    assert(std_cpu.recommended_engram_l3_hot_rows(272) == 0);

    fs::remove_all(root);
    fs::remove_all(root2);
    std::printf("test_cpu_cache_info_cpu: ALL PASS (host: %s)\n", xe2::cpu_cache_info().summary().c_str());
    return 0;
}
