// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the DeepSeek-V4.1 Engram background row prefetch (DsEngramPrefetch):
//  E1  byte-exact staging of both Engram layers across token tiles (FP8 payload 256 and LM4 payload 128, mixed in
//      one store), with duplicate rows, a padded tail tile, and more distinct rows than the row cache holds
//  E2  wait_rows publishes progress per tile; done_rows is monotone; requesting an unknown layer or a row range
//      beyond the call fails closed
//  E3  a worker error (hashed row out of range) is rethrown by wait_rows on the layer that hit it
//  E4  constructor validation fails closed (null rows, bad geometry, null staging, unknown layer)
//  E5  destroying a prefetch while the worker is still fetching joins cleanly and promptly

#include "../src/deepseek_v41_engram.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;
namespace fs = std::filesystem;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static void write_safetensors(const fs::path& path, const std::vector<std::string>& names,
                              const std::vector<std::string>& dtypes, const std::vector<std::vector<int64_t>>& shapes,
                              const std::vector<std::vector<uint8_t>>& data) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + names[i] + "\":{\"dtype\":\"" + dtypes[i] + "\",\"shape\":[";
        for (size_t d = 0; d < shapes[i].size(); ++d) {
            if (d) hdr += ",";
            hdr += std::to_string(shapes[i][d]);
        }
        const uint64_t end = off + data[i].size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    while ((hdr.size() + 8) % 8 != 0) hdr.push_back(' ');
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("cannot write " + path.string());
    const uint64_t hlen = hdr.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), (std::streamsize)hdr.size());
    for (const auto& d : data)
        if (!d.empty()) ofs.write(reinterpret_cast<const char*>(d.data()), (std::streamsize)d.size());
    ofs.close();
    if (!ofs) throw std::runtime_error("short write " + path.string());
}

// Deterministic table contents so the expected staged bytes can be computed independently of the store.
struct Tables {
    int rows1 = 900, rows14 = 500;          // engram layer 0 (model layer 1, FP8) / engram layer 1 (model layer 14, LM4)
    int n_tokens = 200, n_layers = 2, cols = 6;
    std::vector<uint8_t> fp8_w, fp8_s;      // [rows1, 256] / [rows1, 8]
    std::vector<uint8_t> lm4_w, lm4_s;      // [rows14, 128] / [rows14, 8]
    std::vector<int64_t> erows;             // [n_tokens, n_layers, cols]
    fs::path dir;

    explicit Tables(const fs::path& root) : dir(root) {
        auto fill = [](std::vector<uint8_t>& v, size_t n, uint32_t seed, uint32_t width) {
            v.resize(n);
            for (size_t i = 0; i < n; ++i) v[i] = (uint8_t)(((i * 37u + seed) ^ ((i / (size_t)width) * 11u)) & 0xFFu);
        };
        fill(fp8_w, (size_t)rows1 * 256, 0x51u, 256);
        fill(fp8_s, (size_t)rows1 * 8, 0x93u, 8);
        fill(lm4_w, (size_t)rows14 * 128, 0x27u, 128);
        fill(lm4_s, (size_t)rows14 * 8, 0xA5u, 8);
        std::mt19937 rng(20261114u);
        erows.resize((size_t)n_tokens * n_layers * cols);
        for (int t = 0; t < n_tokens; ++t)
            for (int l = 0; l < n_layers; ++l)
                for (int c = 0; c < cols; ++c) {
                    const int lim = l == 0 ? rows1 : rows14;
                    erows[((size_t)t * n_layers + l) * cols + c] = (int64_t)(rng() % (unsigned)lim);
                }
    }

    fs::path write() const {
        fs::create_directories(dir);
        write_safetensors(dir / "engram_fp8.safetensors",
                          {"layers.1.engram.embed.weight", "layers.1.engram.embed.scale"},
                          {"F8_E4M3", "F8_E8M0"}, {{rows1, 256}, {rows1, 8}}, {fp8_w, fp8_s});
        // LM4 file for model layer 14
        DsEngramLm4Header h{};
        std::memcpy(h.magic, "XEDSLM4\0", 8);
        h.version = 1;
        h.format = 1;
        h.num_rows = (uint64_t)rows14;
        h.row_dim = 256;
        h.row_bytes = 136;
        h.block_size = 32;
        h.layer_id = 14;
        for (int i = 0; i < 16; ++i) h.centroids[i] = -1.5f + 0.2f * (float)i;
        h.nibble_order = 0;
        h.data_offset = sizeof(DsEngramLm4Header);
        const fs::path lm4 = dir / ds_engram_lm4_filename(14);
        std::ofstream ofs(lm4, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("cannot write " + lm4.string());
        ofs.write(reinterpret_cast<const char*>(&h), (std::streamsize)sizeof(h));
        std::vector<uint8_t> rowbuf((size_t)rows14 * 136);
        for (int r = 0; r < rows14; ++r) {
            std::memcpy(rowbuf.data() + (size_t)r * 136, lm4_w.data() + (size_t)r * 128, 128);
            std::memcpy(rowbuf.data() + (size_t)r * 136 + 128, lm4_s.data() + (size_t)r * 8, 8);
        }
        ofs.write(reinterpret_cast<const char*>(rowbuf.data()), (std::streamsize)rowbuf.size());
        ofs.close();
        if (!ofs) throw std::runtime_error("short write " + lm4.string());
        return dir;
    }

    // Expected staged bytes for engram layer li (0 = FP8 layer 1, 1 = LM4 layer 14) in row-list order.
    void expected(int li, std::vector<uint8_t>& codes, std::vector<uint8_t>& scales) const {
        const int pb = li == 0 ? 256 : 128;
        const size_t nrows = (size_t)n_tokens * (size_t)cols;
        codes.resize(nrows * (size_t)pb);
        scales.resize(nrows * (size_t)DsEngramStore::kScaleBytes);
        for (int j = 0; j < (int)nrows; ++j) {
            const int t = j / cols, c = j % cols;
            const int64_t r = erows[((size_t)t * n_layers + li) * cols + c];
            if (li == 0) {
                std::memcpy(codes.data() + (size_t)j * pb, fp8_w.data() + (size_t)r * pb, (size_t)pb);
                std::memcpy(scales.data() + (size_t)j * 8, fp8_s.data() + (size_t)r * 8, 8);
            } else {
                std::memcpy(codes.data() + (size_t)j * pb, lm4_w.data() + (size_t)r * pb, (size_t)pb);
                std::memcpy(scales.data() + (size_t)j * 8, lm4_s.data() + (size_t)r * 8, 8);
            }
        }
    }
};

static std::unique_ptr<DsEngramStore> make_store(SafetensorsStore& st, const Tables& tb) {
    st.open_file((tb.dir / "engram_fp8.safetensors").string());
    return std::make_unique<DsEngramStore>(std::vector<const SafetensorsStore*>{&st}, std::vector<std::string>{tb.dir.string()},
                                           std::vector<int>{1, 14}, std::vector<int64_t>{tb.rows1, tb.rows14},
                                           DsEngramFormat::Auto, /*cache_rows=*/1024, /*threads=*/2);
}

static void test_staging_byte_exact(const Tables& tb) {
    SafetensorsStore st;
    auto store = make_store(st, tb);
    const int nrows = tb.n_tokens * tb.cols;
    std::vector<uint8_t> c0((size_t)nrows * 256, 0xEE), s0((size_t)nrows * 8, 0xEE);
    std::vector<uint8_t> c1((size_t)nrows * 128, 0xEE), s1((size_t)nrows * 8, 0xEE);
    std::vector<uint8_t> xc0, xs0, xc1, xs1;
    tb.expected(0, xc0, xs0);
    tb.expected(1, xc1, xs1);
    {
        std::vector<DsEngramPrefetch::Layer> layers = {{0, c0.data(), s0.data()}, {1, c1.data(), s1.data()}};
        DsEngramPrefetch pf(*store, layers, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols, /*tile=*/7);
        CHECK(pf.row_count() == (size_t)nrows, "row_count %zu", pf.row_count());
        const int tile = 7;
        for (int s0t = 0; s0t < tb.n_tokens; s0t += tile) {
            const int ss = std::min(tile, tb.n_tokens - s0t);
            const size_t row0 = (size_t)s0t * tb.cols, row_end = row0 + (size_t)ss * tb.cols;
            pf.wait_rows(0, row_end);
            CHECK(pf.done_rows(0) >= row_end, "layer 0 published %zu rows, needed %zu", pf.done_rows(0), row_end);
            CHECK(std::memcmp(c0.data() + row0 * 256, xc0.data() + row0 * 256, (row_end - row0) * 256) == 0,
                  "layer 0 codes mismatch at tile %d", s0t);
            CHECK(std::memcmp(s0.data() + row0 * 8, xs0.data() + row0 * 8, (row_end - row0) * 8) == 0,
                  "layer 0 scales mismatch at tile %d", s0t);
        }
        for (int s0t = 0; s0t < tb.n_tokens; s0t += tile) {
            const int ss = std::min(tile, tb.n_tokens - s0t);
            const size_t row0 = (size_t)s0t * tb.cols, row_end = row0 + (size_t)ss * tb.cols;
            pf.wait_rows(1, row_end);
            CHECK(std::memcmp(c1.data() + row0 * 128, xc1.data() + row0 * 128, (row_end - row0) * 128) == 0,
                  "layer 1 codes mismatch at tile %d", s0t);
            CHECK(std::memcmp(s1.data() + row0 * 8, xs1.data() + row0 * 8, (row_end - row0) * 8) == 0,
                  "layer 1 scales mismatch at tile %d", s0t);
        }
        // The whole staging buffer must match end to end, including the padded tail tile (200 = 28 * 7 + 4).
        CHECK(pf.done_rows(0) == (size_t)nrows && pf.done_rows(1) == (size_t)nrows, "prefetch did not complete");
        CHECK(c0 == xc0 && s0 == xs0, "layer 0 staging differs from the table rows");
        CHECK(c1 == xc1 && s1 == xs1, "layer 1 staging differs from the table rows");
        CHECK(pf.done_rows(7) == 0, "unknown layer must report 0 rows");
    }
}

static void test_wait_rows_contract(const Tables& tb) {
    SafetensorsStore st;
    auto store = make_store(st, tb);
    const int nrows = tb.n_tokens * tb.cols;
    std::vector<uint8_t> c0((size_t)nrows * 256), s0((size_t)nrows * 8);
    std::vector<uint8_t> c1((size_t)nrows * 128), s1((size_t)nrows * 8);
    std::vector<DsEngramPrefetch::Layer> layers = {{0, c0.data(), s0.data()}, {1, c1.data(), s1.data()}};
    DsEngramPrefetch pf(*store, layers, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols, /*tile=*/7);
    pf.wait_rows(0, (size_t)tb.cols);   // first token of layer 0
    CHECK(pf.done_rows(0) >= (size_t)tb.cols, "first tile must publish at least one token of rows");
    pf.wait_rows(0, 0);                 // trivially satisfied
    bool threw = false;
    try { pf.wait_rows(1, (size_t)nrows + 1); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "wait_rows beyond the call's rows must fail closed");
    threw = false;
    try { pf.wait_rows(3, 1); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "wait_rows for a layer that was not requested must fail closed");
    pf.wait_rows(1, (size_t)nrows);
    CHECK(pf.done_rows(1) == (size_t)nrows, "layer 1 must complete");
}

static void test_worker_error_propagates(const Tables& tb) {
    // Out-of-range hashed row on engram layer 1 only: layer 0 must still complete, layer 1 must rethrow.
    Tables bad = tb;
    bad.erows[((size_t)5 * bad.n_layers + 1) * bad.cols + 2] = bad.rows14;   // == table rows -> out of range
    SafetensorsStore st;
    auto store = make_store(st, bad);
    const int nrows = tb.n_tokens * tb.cols;
    std::vector<uint8_t> c0((size_t)nrows * 256), s0((size_t)nrows * 8);
    std::vector<uint8_t> c1((size_t)nrows * 128), s1((size_t)nrows * 8);
    std::vector<DsEngramPrefetch::Layer> layers = {{0, c0.data(), s0.data()}, {1, c1.data(), s1.data()}};
    DsEngramPrefetch pf(*store, layers, bad.erows.data(), bad.n_tokens, bad.n_layers, bad.cols, /*tile=*/7);
    pf.wait_rows(0, (size_t)nrows);
    CHECK(pf.done_rows(0) == (size_t)nrows, "layer 0 must finish before layer 1 fails");
    bool threw = false;
    std::string msg;
    try { pf.wait_rows(1, (size_t)nrows); } catch (const std::exception& e) { threw = true; msg = e.what(); }
    CHECK(threw && msg.find("out of range") != std::string::npos, "layer 1 error must propagate (got \"%s\")", msg.c_str());
}

static void test_ctor_validation(const Tables& tb) {
    SafetensorsStore st;
    auto store = make_store(st, tb);
    std::vector<uint8_t> c((size_t)tb.n_tokens * tb.cols * 256), s((size_t)tb.n_tokens * tb.cols * 8);
    auto throws = [](auto&& fn) {
        try { fn(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
        return false;
    };
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, c.data(), s.data()}}, nullptr, tb.n_tokens, tb.n_layers, tb.cols); }),
          "null rows must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, c.data(), s.data()}}, tb.erows.data(), -1, tb.n_layers, tb.cols); }),
          "negative token count must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, c.data(), s.data()}}, tb.erows.data(), tb.n_tokens, tb.n_layers, 0); }),
          "zero columns must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, c.data(), s.data()}}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols, 0); }),
          "zero tile must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols); }),
          "empty layer list must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{2, c.data(), s.data()}}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols); }),
          "layer index >= n_layers must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{-1, c.data(), s.data()}}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols); }),
          "negative layer index must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, nullptr, s.data()}}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols); }),
          "null codes staging must fail closed");
    CHECK(throws([&] { DsEngramPrefetch pf(*store, {{0, c.data(), nullptr}}, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols); }),
          "null scales staging must fail closed");
}

static void test_early_destroy_joins(const Tables& tb) {
    SafetensorsStore st;
    auto store = make_store(st, tb);
    const int nrows = tb.n_tokens * tb.cols;
    std::vector<uint8_t> c0((size_t)nrows * 256), s0((size_t)nrows * 8);
    std::vector<uint8_t> c1((size_t)nrows * 128), s1((size_t)nrows * 8);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) {
        std::vector<DsEngramPrefetch::Layer> layers = {{0, c0.data(), s0.data()}, {1, c1.data(), s1.data()}};
        DsEngramPrefetch pf(*store, layers, tb.erows.data(), tb.n_tokens, tb.n_layers, tb.cols, /*tile=*/7);
        if (i % 2) pf.wait_rows(0, 7);
        // destroyed while the worker may still be fetching the remaining tiles
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ms < 10000.0, "early destroy must stop the worker promptly (%.1f ms for 20 prefetches)", ms);
}

int main() {
    std::printf("=== DeepSeek-V4.1 Engram Prefetch CPU Tests ===\n");
    const fs::path root = fs::temp_directory_path() / "xe_test_dsv41_engram_prefetch";
    fs::remove_all(root);
    try {
        Tables tb(root);
        tb.write();
        test_staging_byte_exact(tb);
        test_wait_rows_contract(tb);
        test_worker_error_propagates(tb);
        test_ctor_validation(tb);
        test_early_destroy_joins(tb);
    } catch (const std::exception& e) {
        std::printf("  FAIL exception: %s\n", e.what());
        ++g_fail;
    }
    fs::remove_all(root);
    std::printf("%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
