// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1-Flash Engram: n-gram hashing (inference/engram.py NgramHashState) and the row store.
//
// Hashing runs on the host: it depends only on token ids, and the row ids are needed on the host anyway to read the
// table rows. The hash constants (compressed-token map, per-layer multipliers, primes, offsets, compressed pad id) are
// NOT recomputed here: they come from the official engram.py and are stored as `engram.*` tensors (see
// docs/DEEPSEEK-V41-FLASH-CHECKPOINT-SCHEMA.md), so a tokenizer or RNG mismatch cannot silently rehash the table.
//
// Row store. Each Engram layer table is one of:
//   FP8 (native)  `layers.<L>.engram.embed.weight` F8_E4M3 [rows, 256] + `layers.<L>.engram.embed.scale` F8_E8M0
//                 [rows, 8] in any safetensors file of the model directory or of an --engram-dir directory;
//   LM4           `engram_layer_<L>_lm4.bin` (DsEngramLm4Header, then rows of 128 B nibbles + 8 B e8m0 scales) in the
//                 model directory or an --engram-dir directory, symlinks followed.
// Rows are read with pread (O_DIRECT through an aligned bounce when the file system allows it) into a RAM row cache
// (LRU, whole rows), so layer 1 and layer 14 can sit on different disks. A forward call fetches its rows through a
// DsEngramPrefetch worker so the reads overlap the GPU work of the layers before each Engram layer.
#include "qwen4_moe_tiers.hpp"
#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct DsEngramHash {
    int n_layers = 0;            // engram layers
    int max_ngram = 0;           // 4: orders 2..4
    int n_heads = 0;             // 8
    int pad_id = 0;              // compressed pad id
    std::vector<int32_t> token_map;          // [vocab]
    std::vector<int64_t> multipliers;        // [n_layers, max_ngram]
    std::vector<int64_t> primes;             // [n_layers, max_ngram - 1, n_heads]
    std::vector<int64_t> offsets;            // [n_layers, (max_ngram - 1) * n_heads]
    std::vector<int64_t> history;            // compressed ids per position (the NgramHashState cache)

    int cols() const { return (max_ngram - 1) * n_heads; }
    // Rows for positions [start, start + n): out[(t * n_layers + l) * cols + c].
    void hash(const int32_t* ids, int n, int start, std::vector<int64_t>& out);
};

// LM4 Engram table file header (version 1). Little-endian, 4096 bytes; row r starts at data_offset + r * row_bytes:
// 128 bytes of 4-bit codes (value 2j in the low nibble of byte j, value 2j+1 in the high nibble), then 8 ue8m0
// scales (one per 32 values). Decoded value = centroids[code] * 2^(scale - 127) (scale 0 decodes as 2^-127), rounded
// to bf16, exactly like a native FP8 row decodes e4m3(code) * 2^(scale - 127).
struct DsEngramLm4Header {
    char magic[8];               // "XEDSLM4\0"
    uint32_t version;            // 1
    uint32_t format;             // 1 = LM4_E8M0_ROW256
    uint64_t num_rows;           // == engram_num_embeddings of this layer
    uint32_t row_dim;            // 256
    uint32_t row_bytes;          // 136
    uint32_t block_size;         // 32 values per scale
    uint32_t layer_id;           // model layer id of this table (1 or 14 for the released model)
    float centroids[16];         // strictly ascending, finite; any scale (the quantizer chooses)
    uint32_t nibble_order;       // 0 = even value in the low nibble
    uint32_t reserved0;          // 0
    uint8_t source_sha256[32];   // optional provenance of the FP8 source table (all zero = not recorded)
    uint64_t data_offset;        // 4096
    uint8_t reserved[3944];      // zero
};
static_assert(sizeof(DsEngramLm4Header) == 4096, "LM4 header is 4096 bytes");
static_assert(offsetof(DsEngramLm4Header, version) == 8, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, format) == 12, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, num_rows) == 16, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, row_dim) == 24, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, row_bytes) == 28, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, block_size) == 32, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, layer_id) == 36, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, centroids) == 40, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, nibble_order) == 104, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, reserved0) == 108, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, source_sha256) == 112, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, data_offset) == 144, "LM4 header layout");
static_assert(offsetof(DsEngramLm4Header, reserved) == 152, "LM4 header layout");

enum class DsEngramFormat { Auto, Fp8, Lm4 };

// Parses and checks an LM4 header (fail-closed); expected_rows / layer_id from config.json, file_bytes from stat.
DsEngramLm4Header ds_engram_lm4_check_header(const uint8_t* bytes, uint64_t file_bytes, int64_t expected_rows,
                                             int layer_id, const std::string& path);
std::string ds_engram_lm4_filename(int layer_id);   // "engram_layer_<L>_lm4.bin"

class DsEngramStore {
public:
    struct Table {
        int layer = -1;
        DsEngramFormat fmt = DsEngramFormat::Fp8;
        int64_t rows = 0;
        int payload = 256;               // code bytes per row: 256 (FP8) or 128 (LM4)
        std::string where;               // file path(s), for describe()
        // FP8: weight and scale tensors (possibly different files). LM4: fd/off of the single file (row = payload+8).
        int fd_buf = -1, fd_dir = -1;
        uint64_t w_off = 0;
        int sfd_buf = -1, sfd_dir = -1;
        uint64_t s_off = 0;
        float centroids[16] = {};
    };
    static constexpr int kFp8RowBytes = 256;
    static constexpr int kLm4RowBytes = 128;
    static constexpr int kScaleBytes = 8;

    // stores: the model store first, then one store per extra directory. dirs: the model directory first, then the
    // extra directories (searched in that order for LM4 files). fmt: Auto picks the only format present per layer and
    // fails closed when both are present.
    DsEngramStore(const std::vector<const SafetensorsStore*>& stores, const std::vector<std::string>& dirs,
                  const std::vector<int>& layers, const std::vector<int64_t>& rows_per_layer, DsEngramFormat fmt,
                  size_t cache_rows, int threads);
    ~DsEngramStore();
    DsEngramStore(const DsEngramStore&) = delete;
    DsEngramStore& operator=(const DsEngramStore&) = delete;

    // Gather rows of engram layer `li` into codes [n, payload(li)] and scales [n, 8].
    void fetch(int li, const int64_t* rows, size_t n, uint8_t* codes, uint8_t* scales);
    const Table& table(int li) const { return tables_.at((size_t)li); }
    std::string describe() const;
    uint64_t hits() const { return hits_; }
    uint64_t l3_hits() const { return l3_hits_; }
    uint64_t misses() const { return misses_; }

private:
    static constexpr size_t kSlot = kFp8RowBytes + kScaleBytes;
    struct L3HotSlot {
        uint64_t key = UINT64_MAX;
        uint8_t data[kSlot];
    };
    std::vector<Table> tables_;
    std::vector<int> owned_fds_;
    size_t cap_;
    std::vector<uint8_t> cache_;                 // cap_ * kSlot bytes (room for the widest row)
    std::unordered_map<uint64_t, uint32_t> where_;   // key (li << 40 | row) -> slot
    std::vector<uint64_t> key_of_;               // slot -> key (UINT64_MAX free)
    std::vector<uint64_t> stamp_;                // slot -> last use
    std::vector<L3HotSlot> l3_hot_;              // optional direct-mapped L3-resident front-cache (X3D / large L3)
    size_t l3_mask_ = 0;
    uint64_t clock_ = 0, hits_ = 0, l3_hits_ = 0, misses_ = 0;
    size_t next_free_ = 0;
    bool direct_ = true;
    std::unique_ptr<MoePreadPool> pool_;
    uint32_t take_slot();
};

// One forward call's Engram row prefetch. The row ids of every Engram layer depend only on the token ids, so they are
// all known before the first layer runs. A worker thread reads each requested layer's rows (RAM row cache, L3-hot
// front cache, O_DIRECT misses) in token-tile order into the caller's staging buffers, publishing progress after each
// tile; the consumer waits only for the rows of the tile it is about to copy to the device.
class DsEngramPrefetch {
public:
    struct Layer {
        int li = -1;                 // engram layer index (0-based position in the store's table list)
        uint8_t* codes = nullptr;    // [n_tokens * cols * payload(li)] bytes, row j at j * payload(li)
        uint8_t* scales = nullptr;   // [n_tokens * cols * 8] bytes, row j at j * 8
    };
    // rows: the DsEngramHash::hash output of the call, [n_tokens * n_layers * cols]; it must outlive the prefetch.
    // The layers are fetched in the order given (give the earliest model layer first). Progress is published per
    // tile_tokens tokens of a layer.
    DsEngramPrefetch(DsEngramStore& store, std::vector<Layer> layers, const int64_t* rows, int n_tokens, int n_layers,
                     int cols, int tile_tokens = 512);
    ~DsEngramPrefetch();
    DsEngramPrefetch(const DsEngramPrefetch&) = delete;
    DsEngramPrefetch& operator=(const DsEngramPrefetch&) = delete;

    // Blocks until rows [0, row_end) of engram layer li are in that layer's staging buffer (row_end is an index into
    // the layer's row list [0, n_tokens * cols]). Rethrows the worker's error; throws if li was not requested or the
    // worker finished without the requested rows.
    void wait_rows(int li, size_t row_end);
    // Rows already fetched for engram layer li (n_tokens * cols when complete), 0 if li was not requested.
    size_t done_rows(int li) const;
    size_t row_count() const { return row_count_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    size_t row_count_ = 0;
};

} // namespace xe2
