// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Tier-3 NVMe Prefix Cache (XEP3 v1) for Qwen4 engines.
//
// Zero external dependencies, Linux O_DIRECT aligned I/O with graceful buffered fallback (EINVAL /
// EOPNOTSUPP on tmpfs/FUSE), atomic crash-safe temp-file + rename writes, Castagnoli CRC32C over
// header + payload, bounded LRU disk quota, single background writer thread with RAII join and
// deterministic flush(), and strict fail-closed validation on reload.
#include "crc32c.hpp"
#include "qwen4_gdn_state.hpp"
#include "qwen4_kv_layout.hpp"
#include "qwen4_prefix_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xe2 {

static_assert(std::endian::native == std::endian::little,
              "XEP3 v1 on-disk format assumes little-endian host byte order");

// 1. CRC32C: xe_crc32c (src/crc32c.hpp).

// ---------------------------------------------------------------------------
// 2. XEP3 v1 binary format constants & 4096-byte aligned header
// ---------------------------------------------------------------------------
inline constexpr size_t   kXep3Align      = 4096;
inline constexpr uint32_t kXep3Magic      = 0x33504558u; // LE bytes 'X','E','P','3'
inline constexpr uint16_t kXep3Version    = 1u;
inline constexpr uint32_t kXep3MaxRanks   = 32u;
inline constexpr uint8_t  kXep3FlagMtp    = 1u << 0;
inline constexpr uint8_t  kXep3FlagDFlash = 1u << 1;
inline constexpr size_t   kXep3IoChunk    = 4ULL << 20;  // 4 MiB aligned bounce buffer

inline constexpr uint64_t xep3_align_up(uint64_t n) {
    return (n + (kXep3Align - 1)) & ~static_cast<uint64_t>(kXep3Align - 1);
}

struct Xep3RankMeta {
    uint32_t len;                // Q4RankSnapshot::len
    uint8_t  has_mtp;            // 0 or 1
    uint8_t  gdn_state_dtype;    // 0 = F32, 1 = BF16
    uint16_t num_layers;         // layer count of S_state / k_cache arrays
    uint64_t rank_payload_bytes; // exact serialized byte count for this rank in payload
    uint64_t reserved0;          // must be 0
    uint64_t reserved1;          // must be 0
};

static_assert(std::is_standard_layout_v<Xep3RankMeta>);
static_assert(std::is_trivially_copyable_v<Xep3RankMeta>);
static_assert(sizeof(Xep3RankMeta) == 32);

struct Xep3FileHeader {
    uint32_t magic;                      //   0: kXep3Magic ("XEP3")
    uint16_t version;                    //   4: kXep3Version (1)
    uint16_t header_bytes;               //   6: 4096
    uint64_t payload_bytes;              //   8: logical payload bytes starting at offset 4096
    uint64_t disk_bytes;                 //  16: align_up(4096 + payload_bytes, 4096)
    uint8_t  kv_k_quant;                 //  24: q4_kv_quant_wire(kv_layout.k_quant)
    uint8_t  kv_v_quant;                 //  25: q4_kv_quant_wire(kv_layout.v_quant)
    uint8_t  gdn_state_dtype;            //  26: 0 = F32, 1 = BF16
    uint8_t  flags;                      //  27: bit0=has_mtp, bit1=has_dflash
    uint32_t split_len;                  //  28: Q4PrefixEntry::split_len
    uint64_t model_identity_hash;        //  32: 64-bit hash of model config/path/tp/pp/loop
    uint32_t token_count;                //  40: entry.tokens.size()
    uint32_t image_count;                //  44: entry.images.size()
    uint64_t token_hash_64;              //  48: FNV-1a 64-bit hash of tokens[0..token_count)
    uint64_t tokens_bytes;               //  56: token_count * sizeof(int32_t)
    uint32_t rank_count;                 //  64: entry.ranks.size()
    uint32_t df_layer_count;             //  68: entry.df_k_cache.size()
    uint32_t payload_crc32c;             //  72: Castagnoli CRC32C of payload [4096 .. 4096 + payload_bytes)
    uint32_t header_crc32c;              //  76: Castagnoli CRC32C of header [0 .. 4096) with header_crc32c=0
    uint64_t entry_key_hash;             //  80: unique 64-bit key hash
    uint64_t images_hash_64;             //  88: FNV-1a 64-bit hash of Qwen4ImageKey list
    uint64_t created_ns;                 //  96: creation timestamp (informational)
    uint8_t  reserved[24];               // 104..127: must be 0
    Xep3RankMeta ranks[kXep3MaxRanks];   // 128..1151: per-rank metadata (32 * 32 = 1024 B)
    uint8_t  pad[kXep3Align - 1152];     // 1152..4095: must be 0
};

static_assert(std::is_standard_layout_v<Xep3FileHeader>);
static_assert(std::is_trivially_copyable_v<Xep3FileHeader>);
static_assert(sizeof(Xep3FileHeader) == kXep3Align);
static_assert(offsetof(Xep3FileHeader, magic) == 0);
static_assert(offsetof(Xep3FileHeader, payload_bytes) == 8);
static_assert(offsetof(Xep3FileHeader, kv_k_quant) == 24);
static_assert(offsetof(Xep3FileHeader, model_identity_hash) == 32);
static_assert(offsetof(Xep3FileHeader, payload_crc32c) == 72);
static_assert(offsetof(Xep3FileHeader, header_crc32c) == 76);
static_assert(offsetof(Xep3FileHeader, ranks) == 128);

enum class NvmeIoMode : uint8_t {
    Direct   = 0,
    Buffered = 1,
};

constexpr const char* nvme_io_mode_name(NvmeIoMode m) {
    return m == NvmeIoMode::Direct ? "direct" : "buffered";
}

enum class NvmeLoadStatus : uint8_t {
    Ok = 0,
    NotFound,
    IoError,
    BadMagic,
    BadVersion,
    SizeMismatch,
    HeaderCrcMismatch,
    PayloadCrcMismatch,
    ModelIdentityMismatch,
    KvLayoutMismatch,
    GdnDtypeMismatch,
    ModeMismatch,
    TokenMismatch,
    ImageMismatch,
    CorruptPayload,
};

constexpr const char* nvme_load_status_name(NvmeLoadStatus s) {
    switch (s) {
        case NvmeLoadStatus::Ok:                    return "ok";
        case NvmeLoadStatus::NotFound:              return "not_found";
        case NvmeLoadStatus::IoError:               return "io_error";
        case NvmeLoadStatus::BadMagic:              return "bad_magic";
        case NvmeLoadStatus::BadVersion:            return "bad_version";
        case NvmeLoadStatus::SizeMismatch:          return "size_mismatch";
        case NvmeLoadStatus::HeaderCrcMismatch:     return "header_crc_mismatch";
        case NvmeLoadStatus::PayloadCrcMismatch:    return "payload_crc_mismatch";
        case NvmeLoadStatus::ModelIdentityMismatch: return "model_identity_mismatch";
        case NvmeLoadStatus::KvLayoutMismatch:      return "kv_layout_mismatch";
        case NvmeLoadStatus::GdnDtypeMismatch:      return "gdn_dtype_mismatch";
        case NvmeLoadStatus::ModeMismatch:          return "mode_mismatch";
        case NvmeLoadStatus::TokenMismatch:         return "token_mismatch";
        case NvmeLoadStatus::ImageMismatch:         return "image_mismatch";
        case NvmeLoadStatus::CorruptPayload:        return "corrupt_payload";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// 3. Strict CLI / Env Parsing & Model Identity Hash
// ---------------------------------------------------------------------------
inline constexpr int64_t kNvmePrefixDefaultGb = 32;
inline constexpr int64_t kNvmePrefixMinGb     = 1;
inline constexpr int64_t kNvmePrefixMaxGb     = 4096;

struct NvmePrefixCliOptions {
    bool enabled = false;
    std::string dir;
    int64_t max_gb = kNvmePrefixDefaultGb;

    uint64_t max_bytes() const {
        return enabled ? static_cast<uint64_t>(max_gb) * (1ULL << 30) : 0ULL;
    }
};

inline int64_t parse_nvme_prefix_gb_str(const std::string& raw, const char* source_name) {
    if (raw.empty()) {
        throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                 " must be an integer in [1, 4096] GiB (got '')");
    }
    for (size_t i = 0; i < raw.size(); ++i) {
        const char ch = raw[i];
        if (ch < '0' || ch > '9') {
            throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                     " must be a positive integer in [1, 4096] GiB (got '" + raw + "')");
        }
    }
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(raw.c_str(), &end, 10);
    if (end != raw.c_str() + raw.size() || errno == ERANGE ||
        val < kNvmePrefixMinGb || val > kNvmePrefixMaxGb) {
        throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                 " must be an integer in [1, 4096] GiB (got '" + raw + "')");
    }
    return static_cast<int64_t>(val);
}

inline NvmePrefixCliOptions resolve_nvme_prefix_cli(
    bool prefix_cache_enabled,
    bool dir_flag_set, const std::string& dir_flag_val,
    bool gb_flag_set, const std::string& gb_flag_val,
    const char* env_dir = std::getenv("XE_PREFIX_CACHE_NVME_DIR"),
    const char* env_gb  = std::getenv("XE_PREFIX_CACHE_NVME_GB")) {
    NvmePrefixCliOptions out;
    if (dir_flag_set) {
        if (dir_flag_val.empty()) {
            throw std::runtime_error("Fail-closed: --prefix-cache-nvme-dir must be a non-empty directory path");
        }
        out.dir = dir_flag_val;
    } else if (env_dir != nullptr && env_dir[0] != '\0') {
        out.dir = env_dir;
    }

    if (gb_flag_set) {
        out.max_gb = parse_nvme_prefix_gb_str(gb_flag_val, "--prefix-cache-nvme-gb");
    } else if (env_gb != nullptr && env_gb[0] != '\0') {
        out.max_gb = parse_nvme_prefix_gb_str(env_gb, "XE_PREFIX_CACHE_NVME_GB");
    }

    if (!out.dir.empty() && !prefix_cache_enabled) {
        throw std::runtime_error(
            "Fail-closed: --prefix-cache-nvme-dir / XE_PREFIX_CACHE_NVME_DIR cannot be combined with --no-prefix-cache");
    }
    if (gb_flag_set && !prefix_cache_enabled) {
        throw std::runtime_error(
            "Fail-closed: --prefix-cache-nvme-gb cannot be combined with --no-prefix-cache");
    }

    out.enabled = !out.dir.empty();
    return out;
}

inline uint64_t compute_q4_model_identity_hash(const std::string& model_path,
                                               int num_layers, int hidden_size,
                                               int num_kv_heads, int head_dim,
                                               int vocab_size, int tp_size,
                                               int pp_size, int loop_depth = 1,
                                               const std::string& extra_tag = {}) {
    uint64_t h = 0xCBF29CE484222325ULL;
    auto mix_bytes = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h = (h ^ b[i]) * 0x100000001B3ULL;
        }
    };
    auto mix_u64 = [&](uint64_t v) { mix_bytes(&v, sizeof(v)); };
    std::string norm = model_path;
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(model_path, ec);
    if (!ec && !canon.empty()) norm = canon.string();
    mix_u64(norm.size());
    mix_bytes(norm.data(), norm.size());
    mix_u64(static_cast<uint64_t>(num_layers));
    mix_u64(static_cast<uint64_t>(hidden_size));
    mix_u64(static_cast<uint64_t>(num_kv_heads));
    mix_u64(static_cast<uint64_t>(head_dim));
    mix_u64(static_cast<uint64_t>(vocab_size));
    mix_u64(static_cast<uint64_t>(tp_size));
    mix_u64(static_cast<uint64_t>(pp_size));
    mix_u64(static_cast<uint64_t>(loop_depth));
    mix_u64(extra_tag.size());
    if (!extra_tag.empty()) mix_bytes(extra_tag.data(), extra_tag.size());
    return h;
}

// ---------------------------------------------------------------------------
// 4. Internal helpers: 4096-aligned RAII buffer, hashing, streaming codec
// ---------------------------------------------------------------------------
namespace nvme_prefix_detail {

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t bytes) { alloc(bytes); }
    ~AlignedBuf() { reset(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) { o.ptr = nullptr; o.cap = 0; }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) { reset(); ptr = o.ptr; cap = o.cap; o.ptr = nullptr; o.cap = 0; }
        return *this;
    }

    void reset() noexcept {
        if (ptr) std::free(ptr);
        ptr = nullptr;
        cap = 0;
    }

    void alloc(size_t bytes) {
        reset();
        const size_t aligned = static_cast<size_t>(xep3_align_up(std::max<size_t>(bytes, kXep3Align)));
        void* raw = nullptr;
        const int rc = ::posix_memalign(&raw, kXep3Align, aligned);
        if (rc != 0 || !raw) {
            throw std::bad_alloc();
        }
        ptr = static_cast<uint8_t*>(raw);
        cap = aligned;
    }
};

inline uint64_t hash_images(std::span<const Qwen4ImageKey> images) {
    uint64_t h = 0xCBF29CE484222325ULL;
    auto mix = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001B3ULL;
    };
    const uint64_t cnt = images.size();
    mix(&cnt, sizeof(cnt));
    for (const auto& img : images) {
        mix(img.digest.data(), img.digest.size());
        mix(&img.prompt_pos, sizeof(img.prompt_pos));
        mix(&img.num_tokens, sizeof(img.num_tokens));
        mix(&img.grid_h, sizeof(img.grid_h));
        mix(&img.grid_w, sizeof(img.grid_w));
    }
    return h;
}

inline uint64_t compute_entry_key_hash(uint64_t model_identity_hash,
                                       Q4KvLayout kv_layout,
                                       GdnStateDtype gdn_dtype,
                                       bool has_mtp,
                                       bool has_dflash,
                                       int split_len,
                                       uint32_t token_count,
                                       uint64_t token_hash_64,
                                       uint32_t image_count,
                                       uint64_t images_hash_64,
                                       int32_t mtp_next_token = -1) {
    uint64_t h = 0xCBF29CE484222325ULL;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h = (h ^ ((v >> (i * 8)) & 0xFFu)) * 0x100000001B3ULL;
        }
    };
    mix(model_identity_hash);
    mix((static_cast<uint64_t>(q4_kv_quant_wire(kv_layout.k_quant)) << 8) |
        static_cast<uint64_t>(q4_kv_quant_wire(kv_layout.v_quant)));
    mix(static_cast<uint64_t>(gdn_dtype == GdnStateDtype::BF16 ? 1u : 0u));
    mix((has_mtp ? 1ULL : 0ULL) | (has_dflash ? 2ULL : 0ULL));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(split_len)));
    mix(static_cast<uint64_t>(token_count));
    mix(token_hash_64);
    mix(static_cast<uint64_t>(image_count));
    mix(images_hash_64);
    // Keep the XEP3 v1 layout, payload and prefix length unchanged. Within a given
    // prefix, XOR a one-based token ID into its CRC-protected key. Zero is the old
    // unbound key, which remains usable only for target-only requests.
    if (has_mtp && mtp_next_token >= 0) h ^= uint64_t(mtp_next_token) + 1;
    return h;
}

inline int32_t mtp_lookahead(const Xep3FileHeader& hdr, Q4KvLayout layout) {
    if (!(hdr.flags & kXep3FlagMtp)) return -1;
    const uint64_t unbound = compute_entry_key_hash(
        hdr.model_identity_hash, layout, hdr.gdn_state_dtype ? GdnStateDtype::BF16 : GdnStateDtype::F32,
        true, (hdr.flags & kXep3FlagDFlash) != 0, static_cast<int>(hdr.split_len),
        hdr.token_count, hdr.token_hash_64, hdr.image_count, hdr.images_hash_64);
    const uint64_t tag = hdr.entry_key_hash ^ unbound;
    return tag > 0 && tag - 1 <= INT32_MAX ? static_cast<int32_t>(tag - 1) : -1;
}

inline std::string hex_key_u64(uint64_t key_hash, uint32_t token_count) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%016llx_%u",
                  static_cast<unsigned long long>(key_hash), token_count);
    return std::string(buf);
}

inline uint32_t compute_header_crc32c(const Xep3FileHeader& hdr) {
    Xep3FileHeader copy = hdr;
    copy.header_crc32c = 0;
    return xe_crc32c(reinterpret_cast<const uint8_t*>(&copy), sizeof(copy));
}

inline bool all_zero(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != 0) return false;
    }
    return true;
}

// Visit every payload byte of a Q4PrefixEntry in canonical deterministic order.
// Used identically for byte sizing, CRC32C calculation, and streaming aligned writes.
template <typename SinkFn>
inline void visit_entry_payload(const Q4PrefixEntry& e, SinkFn&& sink,
                                std::array<uint64_t, kXep3MaxRanks>* rank_bytes_out = nullptr) {
    auto emit_u8 = [&](uint8_t v) { sink(&v, 1); };
    auto emit_u16 = [&](uint16_t v) { sink(reinterpret_cast<const uint8_t*>(&v), 2); };
    auto emit_u32 = [&](uint32_t v) { sink(reinterpret_cast<const uint8_t*>(&v), 4); };
    auto emit_i32 = [&](int32_t v) { sink(reinterpret_cast<const uint8_t*>(&v), 4); };
    auto emit_u64 = [&](uint64_t v) { sink(reinterpret_cast<const uint8_t*>(&v), 8); };

    auto emit_vec = [&](const std::vector<uint8_t>& v) {
        emit_u64(static_cast<uint64_t>(v.size()));
        if (!v.empty()) sink(v.data(), v.size());
    };
    auto emit_vec_of_vecs = [&](const std::vector<std::vector<uint8_t>>& vv) {
        emit_u32(static_cast<uint32_t>(vv.size()));
        for (const auto& v : vv) emit_vec(v);
    };
    auto emit_cow = [&](const Q4CowBuf& cb) {
        emit_u64(static_cast<uint64_t>(cb.block_bytes));
        emit_u64(static_cast<uint64_t>(cb.total_bytes));
        size_t written = 0;
        for (const auto& blk : cb.blocks) {
            if (blk && !blk->empty()) {
                sink(blk->data(), blk->size());
                written += blk->size();
            }
        }
        if (written != cb.total_bytes) {
            throw std::runtime_error("Fail-closed: Q4CowBuf total_bytes mismatch during XEP3 serialization");
        }
    };
    auto emit_vec_of_cow = [&](const std::vector<Q4CowBuf>& vc) {
        emit_u32(static_cast<uint32_t>(vc.size()));
        for (const auto& cb : vc) emit_cow(cb);
    };

    // 1. Tokens
    if (!e.tokens.empty()) {
        sink(reinterpret_cast<const uint8_t*>(e.tokens.data()), e.tokens.size() * sizeof(int32_t));
    }
    // 2. Images
    for (const auto& img : e.images) {
        sink(img.digest.data(), img.digest.size());
        emit_i32(img.prompt_pos);
        emit_i32(img.num_tokens);
        emit_i32(img.grid_h);
        emit_i32(img.grid_w);
    }
    // 3. Ranks
    if (e.ranks.size() > kXep3MaxRanks) {
        throw std::runtime_error("Fail-closed: Q4PrefixEntry rank count exceeds kXep3MaxRanks");
    }
    for (size_t r = 0; r < e.ranks.size(); ++r) {
        uint64_t r_bytes = 0;
        auto rsink = [&](const uint8_t* p, size_t n) {
            r_bytes += n;
            sink(p, n);
        };
        auto r_u8 = [&](uint8_t v) { rsink(&v, 1); };
        auto r_u16 = [&](uint16_t v) { rsink(reinterpret_cast<const uint8_t*>(&v), 2); };
        auto r_u32 = [&](uint32_t v) { rsink(reinterpret_cast<const uint8_t*>(&v), 4); };
        auto r_u64 = [&](uint64_t v) { rsink(reinterpret_cast<const uint8_t*>(&v), 8); };
        auto r_vec = [&](const std::vector<uint8_t>& v) {
            r_u64(static_cast<uint64_t>(v.size()));
            if (!v.empty()) rsink(v.data(), v.size());
        };
        auto r_vvec = [&](const std::vector<std::vector<uint8_t>>& vv) {
            r_u32(static_cast<uint32_t>(vv.size()));
            for (const auto& v : vv) r_vec(v);
        };
        auto r_cow = [&](const Q4CowBuf& cb) {
            r_u64(static_cast<uint64_t>(cb.block_bytes));
            r_u64(static_cast<uint64_t>(cb.total_bytes));
            size_t written = 0;
            for (const auto& blk : cb.blocks) {
                if (blk && !blk->empty()) {
                    rsink(blk->data(), blk->size());
                    written += blk->size();
                }
            }
            if (written != cb.total_bytes) {
                throw std::runtime_error("Fail-closed: Q4CowBuf total_bytes mismatch during XEP3 rank serialization");
            }
        };
        auto r_vcow = [&](const std::vector<Q4CowBuf>& vc) {
            r_u32(static_cast<uint32_t>(vc.size()));
            for (const auto& cb : vc) r_cow(cb);
        };

        const auto& rk = e.ranks[r];
        r_u32(static_cast<uint32_t>(rk.len));
        r_u8(rk.has_mtp ? 1u : 0u);
        r_u8(rk.gdn_state_dtype == GdnStateDtype::BF16 ? 1u : 0u);
        r_u16(0u);
        r_vec(rk.ple_conv_ring);
        r_vvec(rk.S_state);
        r_vvec(rk.conv_ring);
        r_vcow(rk.k_cache);
        r_vcow(rk.v_cache);
        r_vcow(rk.k_scale);
        r_vcow(rk.v_scale);
        r_vvec(rk.k_sink);
        r_vvec(rk.v_sink);
        r_vvec(rk.idx_raw_k_ring);
        r_vcow(rk.idx_k_pool);
        r_cow(rk.mtp_k_cache);
        r_cow(rk.mtp_v_cache);
        r_cow(rk.mtp_k_scale);
        r_cow(rk.mtp_v_scale);
        r_vec(rk.mtp_k_sink);
        r_vec(rk.mtp_v_sink);
        r_vec(rk.mtp_idx_raw_k_ring);
        r_cow(rk.mtp_idx_k_pool);

        if (rank_bytes_out) (*rank_bytes_out)[r] = r_bytes;
    }
    // 4. DFlash KV
    emit_vec_of_vecs(e.df_k_cache);
    emit_vec_of_vecs(e.df_v_cache);
    (void)emit_u8;
    (void)emit_u16;
    (void)emit_vec_of_cow;
}

inline uint64_t estimate_entry_disk_bytes(const Q4PrefixEntry& e,
                                          uint64_t* payload_bytes_out = nullptr,
                                          std::array<uint64_t, kXep3MaxRanks>* rank_bytes_out = nullptr) {
    uint64_t payload = 0;
    visit_entry_payload(e, [&](const uint8_t*, size_t n) { payload += n; }, rank_bytes_out);
    if (payload_bytes_out) *payload_bytes_out = payload;
    return xep3_align_up(kXep3Align + payload);
}

inline bool write_all_fd(int fd, const uint8_t* buf, size_t n, int& err_out) {
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::write(fd, buf + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            err_out = errno;
            return false;
        }
        if (w == 0) {
            err_out = EIO;
            return false;
        }
        off += static_cast<size_t>(w);
    }
    err_out = 0;
    return true;
}

inline bool read_exact_fd(int fd, uint8_t* buf, size_t n, int& err_out) {
    size_t off = 0;
    while (off < n) {
        const ssize_t r = ::read(fd, buf + off, n - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            err_out = errno;
            return false;
        }
        if (r == 0) {
            err_out = 0; // unexpected EOF
            return false;
        }
        off += static_cast<size_t>(r);
    }
    err_out = 0;
    return true;
}

// Streaming 4096-aligned reader with incremental CRC32C and strict bounds checking.
class AlignedPayloadReader {
    int fd_ = -1;
    uint64_t payload_total_ = 0;
    uint64_t payload_consumed_ = 0;
    uint64_t disk_remaining_ = 0;
    uint32_t crc_ = 0;
    AlignedBuf buf_;
    size_t pos_ = 0;
    size_t avail_ = 0;
    bool io_failed_ = false;
    bool corrupt_ = false;

    bool refill() {
        if (disk_remaining_ == 0) {
            corrupt_ = true;
            return false;
        }
        const size_t want = static_cast<size_t>(std::min<uint64_t>(disk_remaining_, buf_.cap));
        int err = 0;
        if (!read_exact_fd(fd_, buf_.ptr, want, err)) {
            if (err != 0) io_failed_ = true;
            else corrupt_ = true;
            return false;
        }
        disk_remaining_ -= want;
        pos_ = 0;
        avail_ = want;
        return true;
    }

public:
    AlignedPayloadReader(int fd, uint64_t payload_bytes, uint64_t disk_payload_bytes)
        : fd_(fd), payload_total_(payload_bytes), disk_remaining_(disk_payload_bytes) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(
            std::max<uint64_t>(disk_payload_bytes, kXep3Align), kXep3IoChunk));
        buf_.alloc(chunk);
    }

    uint64_t remaining_payload() const { return payload_total_ - payload_consumed_; }
    uint64_t consumed_payload() const { return payload_consumed_; }
    bool io_failed() const { return io_failed_; }
    bool corrupt() const { return corrupt_; }
    uint32_t crc32c() const { return crc_; }

    bool read_bytes(uint8_t* dst, size_t n) {
        if (n > remaining_payload()) {
            corrupt_ = true;
            return false;
        }
        size_t off = 0;
        while (off < n) {
            if (pos_ == avail_) {
                if (!refill()) return false;
            }
            const size_t take = std::min(n - off, avail_ - pos_);
            const uint8_t* src = buf_.ptr + pos_;
            crc_ = xe_crc32c(src, take, crc_);
            if (dst) std::memcpy(dst + off, src, take);
            pos_ += take;
            off += take;
            payload_consumed_ += take;
        }
        return true;
    }

    bool read_u8(uint8_t& v) { return read_bytes(&v, 1); }
    bool read_u16(uint16_t& v) { return read_bytes(reinterpret_cast<uint8_t*>(&v), 2); }
    bool read_u32(uint32_t& v) { return read_bytes(reinterpret_cast<uint8_t*>(&v), 4); }
    bool read_i32(int32_t& v) { return read_bytes(reinterpret_cast<uint8_t*>(&v), 4); }
    bool read_u64(uint64_t& v) { return read_bytes(reinterpret_cast<uint8_t*>(&v), 8); }

    bool read_vec(std::vector<uint8_t>& out) {
        uint64_t sz = 0;
        if (!read_u64(sz) || sz > remaining_payload()) {
            corrupt_ = true;
            return false;
        }
        out.resize(static_cast<size_t>(sz));
        return sz == 0 || read_bytes(out.data(), static_cast<size_t>(sz));
    }

    bool read_vec_of_vecs(std::vector<std::vector<uint8_t>>& out, size_t max_count = 1024) {
        uint32_t cnt = 0;
        if (!read_u32(cnt) || cnt > max_count) {
            corrupt_ = true;
            return false;
        }
        out.resize(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!read_vec(out[i])) return false;
        }
        return true;
    }

    bool read_cow(Q4CowBuf& out) {
        uint64_t blk_bytes = 0;
        uint64_t tot_bytes = 0;
        if (!read_u64(blk_bytes) || !read_u64(tot_bytes) || tot_bytes > remaining_payload()) {
            corrupt_ = true;
            return false;
        }
        out.clear();
        out.block_bytes = static_cast<size_t>(blk_bytes);
        out.total_bytes = static_cast<size_t>(tot_bytes);
        if (tot_bytes == 0) return true;
        const size_t step = (blk_bytes > 0) ? static_cast<size_t>(blk_bytes) : static_cast<size_t>(tot_bytes);
        const size_t n_blocks = static_cast<size_t>((tot_bytes + step - 1) / step);
        if (n_blocks > 65536u) {
            corrupt_ = true;
            return false;
        }
        out.blocks.reserve(n_blocks);
        size_t left = static_cast<size_t>(tot_bytes);
        while (left > 0) {
            const size_t len = std::min(step, left);
            auto blk = std::make_shared<Q4PageBytes>(len);
            if (!read_bytes(blk->data(), len)) return false;
            out.blocks.push_back(std::move(blk));
            left -= len;
        }
        return true;
    }

    bool read_vec_of_cow(std::vector<Q4CowBuf>& out, size_t max_count = 1024) {
        uint32_t cnt = 0;
        if (!read_u32(cnt) || cnt > max_count) {
            corrupt_ = true;
            return false;
        }
        out.resize(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!read_cow(out[i])) return false;
        }
        return true;
    }

    // Verify all trailing alignment padding bytes after payload_total_ are zero.
    bool verify_zero_tail() {
        if (payload_consumed_ != payload_total_) {
            corrupt_ = true;
            return false;
        }
        while (pos_ < avail_) {
            if (buf_.ptr[pos_++] != 0) {
                corrupt_ = true;
                return false;
            }
        }
        while (disk_remaining_ > 0) {
            if (!refill()) return false;
            if (!all_zero(buf_.ptr, avail_)) {
                corrupt_ = true;
                return false;
            }
            pos_ = avail_;
        }
        return true;
    }
};

// Streaming 4096-aligned writer using a bounded bounce buffer.
class AlignedFileWriter {
    int fd_ = -1;
    AlignedBuf buf_;
    size_t used_ = 0;
    int last_err_ = 0;
    bool ok_ = true;

    bool flush_buf() {
        if (used_ == 0) return true;
        int err = 0;
        if (!write_all_fd(fd_, buf_.ptr, used_, err)) {
            last_err_ = err;
            ok_ = false;
            return false;
        }
        used_ = 0;
        return true;
    }

public:
    AlignedFileWriter(int fd, uint64_t disk_bytes) : fd_(fd) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(
            std::max<uint64_t>(disk_bytes, kXep3Align), kXep3IoChunk));
        buf_.alloc(chunk);
    }

    bool ok() const { return ok_; }
    int last_errno() const { return last_err_; }

    void write(const uint8_t* data, size_t n) {
        if (!ok_ || n == 0) return;
        size_t off = 0;
        while (off < n) {
            const size_t space = buf_.cap - used_;
            const size_t take = std::min(space, n - off);
            std::memcpy(buf_.ptr + used_, data + off, take);
            used_ += take;
            off += take;
            if (used_ == buf_.cap) {
                if (!flush_buf()) return;
            }
        }
    }

    bool finish_aligned(bool do_fsync, bool drop_page_cache) {
        if (!ok_) return false;
        if (used_ > 0) {
            const size_t aligned = static_cast<size_t>(xep3_align_up(used_));
            if (aligned > used_) std::memset(buf_.ptr + used_, 0, aligned - used_);
            used_ = aligned;
            if (!flush_buf()) return false;
        }
        if (do_fsync) {
            if (::fsync(fd_) != 0) {
                last_err_ = errno;
                ok_ = false;
                return false;
            }
        }
        if (drop_page_cache) {
            (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        }
        return true;
    }
};

} // namespace nvme_prefix_detail

// ---------------------------------------------------------------------------
// 5. NvmePrefixStore: bounded-quota Tier-3 NVMe spillover store
// ---------------------------------------------------------------------------
struct NvmePrefixConfig {
    std::string dir;
    uint64_t max_bytes = static_cast<uint64_t>(kNvmePrefixDefaultGb) * (1ULL << 30);
    uint64_t model_identity_hash = 0;
    Q4KvLayout kv_layout = Q4KvLayout::symmetric(Q4KvQuant::Bf16);
    bool fsync_writes = false;
    size_t max_pending_spills = 16;
};

// Verify that `dir` can be created (if missing) and written to. Fails closed on any permission,
// non-directory, or filesystem error before model loading begins.
inline void verify_nvme_prefix_dir_writable(const std::string& dir) {
    if (dir.empty()) {
        throw std::runtime_error("Fail-closed: NVMe prefix cache directory path is empty");
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::exists(dir, ec)) {
        if (!fs::is_directory(dir, ec)) {
            throw std::runtime_error("Fail-closed: --prefix-cache-nvme-dir '" + dir + "' exists but is not a directory");
        }
    } else {
        if (!fs::create_directories(dir, ec) && ec) {
            throw std::runtime_error("Fail-closed: cannot create --prefix-cache-nvme-dir '" + dir +
                                     "': " + ec.message());
        }
    }
    const std::string probe = dir + "/.tmp.probe." + std::to_string(::getpid());
    const int fd = ::open(probe.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: --prefix-cache-nvme-dir '" + dir +
                                 "' is not writable: " + std::strerror(errno));
    }
    ::close(fd);
    ::unlink(probe.c_str());
}

class NvmePrefixStore : public Q4PrefixTier3 {
public:
    struct IndexEntry {
        std::string key;
        std::string path;
        uint64_t disk_bytes = 0;
        uint64_t payload_bytes = 0;
        uint64_t token_hash_64 = 0;
        uint64_t images_hash_64 = 0;
        uint32_t token_count = 0;
        uint32_t image_count = 0;
        int split_len = 0;
        bool has_mtp = false;
        int32_t mtp_next_token = -1;
        bool has_dflash = false;
        GdnStateDtype gdn_state_dtype = GdnStateDtype::F32;
        Q4KvLayout kv_layout{};
        uint64_t model_identity_hash = 0;
        uint64_t lru_tick = 0;
    };

private:
    struct PendingSpill {
        std::string key;
        std::shared_ptr<const Q4PrefixEntry> entry;
    };

    struct DroppedRecord {
        uint64_t token_hash_64 = 0;
        uint32_t token_count = 0;
        bool has_mtp = false;
        bool has_dflash = false;
        GdnStateDtype gdn_state_dtype = GdnStateDtype::F32;
        const char* reason = "";
    };
    static constexpr size_t kMaxDropped = 64;

    NvmePrefixConfig cfg_;
    std::atomic<NvmeIoMode> io_mode_{NvmeIoMode::Direct};
    std::atomic<bool> logged_buffered_fallback_{false};
    std::atomic<uint64_t> tmp_seq_{0};

    // Counters (thread-safe atomics)
    std::atomic<uint64_t> tier3_hits_{0};
    std::atomic<uint64_t> tier3_spills_{0};
    std::atomic<uint64_t> tier3_bytes_read_{0};
    std::atomic<uint64_t> tier3_bytes_written_{0};
    std::atomic<uint64_t> tier3_corrupt_rejects_{0};
    std::atomic<uint64_t> tier3_evictions_{0};
    std::atomic<uint64_t> tier3_oversized_refusals_{0};
    uint64_t startup_tmp_cleaned_ = 0;

    // On-disk index protected by index_mu_
    mutable std::mutex index_mu_;
    std::unordered_map<std::string, IndexEntry> index_;
    uint64_t cur_disk_bytes_ = 0;
    uint64_t lru_tick_ = 0;
    std::vector<DroppedRecord> dropped_;

    // Background writer queue protected by queue_mu_
    mutable std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::condition_variable flush_cv_;
    std::deque<PendingSpill> pending_;
    PendingSpill in_flight_{};
    bool writing_ = false;
    bool stopping_ = false;
    std::thread writer_thread_;

    void switch_to_buffered(int err) {
        io_mode_.store(NvmeIoMode::Buffered, std::memory_order_relaxed);
        if (!logged_buffered_fallback_.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[prefix-cache-nvme] O_DIRECT unsupported on '%s' (%s); "
                         "falling back to buffered I/O with POSIX_FADV_DONTNEED\n",
                         cfg_.dir.c_str(), std::strerror(err));
        }
    }

    static bool is_direct_unsupported_errno(int err) {
        return err == EINVAL || err == EOPNOTSUPP || err == EPERM;
    }

    int open_read_fd(const std::string& path, bool& used_direct_out) {
        if (io_mode_.load(std::memory_order_relaxed) == NvmeIoMode::Direct) {
            const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (fd >= 0) {
                used_direct_out = true;
                return fd;
            }
            if (!is_direct_unsupported_errno(errno)) {
                used_direct_out = false;
                return -1;
            }
            switch_to_buffered(errno);
        }
        used_direct_out = false;
        return ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }

    int open_write_fd(const std::string& path, bool& used_direct_out) {
        if (io_mode_.load(std::memory_order_relaxed) == NvmeIoMode::Direct) {
            const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_DIRECT, 0600);
            if (fd >= 0) {
                used_direct_out = true;
                return fd;
            }
            if (!is_direct_unsupported_errno(errno)) {
                used_direct_out = false;
                return -1;
            }
            switch_to_buffered(errno);
        }
        used_direct_out = false;
        return ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    }

    void probe_dir_and_io_mode() {
        verify_nvme_prefix_dir_writable(cfg_.dir);
        const std::string probe = cfg_.dir + "/.tmp.odirect_probe." + std::to_string(::getpid());
        nvme_prefix_detail::AlignedBuf page(kXep3Align);
        std::memset(page.ptr, 0, kXep3Align);
        bool used_direct = false;
        int fd = open_write_fd(probe, used_direct);
        if (fd < 0) {
            throw std::runtime_error("Fail-closed: cannot open probe file in '" + cfg_.dir +
                                     "': " + std::strerror(errno));
        }
        int werr = 0;
        if (!nvme_prefix_detail::write_all_fd(fd, page.ptr, kXep3Align, werr)) {
            ::close(fd);
            ::unlink(probe.c_str());
            if (used_direct && is_direct_unsupported_errno(werr)) {
                switch_to_buffered(werr);
                fd = ::open(probe.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
                if (fd < 0 || !nvme_prefix_detail::write_all_fd(fd, page.ptr, kXep3Align, werr)) {
                    if (fd >= 0) ::close(fd);
                    ::unlink(probe.c_str());
                    throw std::runtime_error("Fail-closed: buffered probe write failed in '" + cfg_.dir +
                                             "': " + std::strerror(werr ? werr : errno));
                }
            } else {
                throw std::runtime_error("Fail-closed: probe write failed in '" + cfg_.dir +
                                         "': " + std::strerror(werr));
            }
        }
        ::close(fd);
        ::unlink(probe.c_str());
    }

    void remember_dropped_locked(const DroppedRecord& d) {
        std::erase_if(dropped_, [&](const DroppedRecord& x) {
            return x.token_count == d.token_count && x.token_hash_64 == d.token_hash_64 &&
                   x.has_mtp == d.has_mtp && x.has_dflash == d.has_dflash &&
                   x.gdn_state_dtype == d.gdn_state_dtype;
        });
        if (dropped_.size() >= kMaxDropped) dropped_.erase(dropped_.begin());
        dropped_.push_back(d);
    }

    void forget_dropped_locked(uint64_t token_hash_64, uint32_t token_count,
                               bool has_mtp, bool has_dflash, GdnStateDtype gdn) {
        std::erase_if(dropped_, [&](const DroppedRecord& x) {
            return x.token_count == token_count && x.token_hash_64 == token_hash_64 &&
                   x.has_mtp == has_mtp && x.has_dflash == has_dflash &&
                   x.gdn_state_dtype == gdn;
        });
    }

    static bool validate_header_structure(const Xep3FileHeader& hdr, uint64_t file_size,
                                          NvmeLoadStatus& status_out) {
        if (hdr.magic != kXep3Magic) {
            status_out = NvmeLoadStatus::BadMagic;
            return false;
        }
        if (hdr.version != kXep3Version) {
            status_out = NvmeLoadStatus::BadVersion;
            return false;
        }
        if (hdr.header_bytes != kXep3Align) {
            status_out = NvmeLoadStatus::CorruptPayload;
            return false;
        }
        if (nvme_prefix_detail::compute_header_crc32c(hdr) != hdr.header_crc32c) {
            status_out = NvmeLoadStatus::HeaderCrcMismatch;
            return false;
        }
        if (!nvme_prefix_detail::all_zero(hdr.reserved, sizeof(hdr.reserved)) ||
            !nvme_prefix_detail::all_zero(hdr.pad, sizeof(hdr.pad))) {
            status_out = NvmeLoadStatus::CorruptPayload;
            return false;
        }
        if (hdr.disk_bytes != file_size || hdr.disk_bytes < kXep3Align ||
            (hdr.disk_bytes % kXep3Align) != 0 ||
            hdr.disk_bytes != xep3_align_up(kXep3Align + hdr.payload_bytes)) {
            status_out = NvmeLoadStatus::SizeMismatch;
            return false;
        }
        if (hdr.gdn_state_dtype > 1u || (hdr.flags & ~static_cast<uint8_t>(kXep3FlagMtp | kXep3FlagDFlash)) != 0u) {
            status_out = NvmeLoadStatus::CorruptPayload;
            return false;
        }
        const auto kq = q4_kv_quant_from_wire(hdr.kv_k_quant);
        const auto vq = q4_kv_quant_from_wire(hdr.kv_v_quant);
        if (!kq || !vq || !q4_kv_layout_supported(Q4KvLayout{*kq, *vq})) {
            status_out = NvmeLoadStatus::KvLayoutMismatch;
            return false;
        }
        if (hdr.token_count == 0 ||
            hdr.tokens_bytes != static_cast<uint64_t>(hdr.token_count) * sizeof(int32_t) ||
            hdr.tokens_bytes > hdr.payload_bytes ||
            hdr.rank_count > kXep3MaxRanks) {
            status_out = NvmeLoadStatus::CorruptPayload;
            return false;
        }
        for (uint32_t r = 0; r < hdr.rank_count; ++r) {
            if (hdr.ranks[r].has_mtp > 1u || hdr.ranks[r].gdn_state_dtype > 1u ||
                hdr.ranks[r].reserved0 != 0 || hdr.ranks[r].reserved1 != 0) {
                status_out = NvmeLoadStatus::CorruptPayload;
                return false;
            }
        }
        status_out = NvmeLoadStatus::Ok;
        return true;
    }

    NvmeLoadStatus read_header_only(const std::string& path, Xep3FileHeader& hdr_out,
                                    uint64_t& file_size_out) {
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) {
            return (errno == ENOENT) ? NvmeLoadStatus::NotFound : NvmeLoadStatus::IoError;
        }
        if (!S_ISREG(st.st_mode)) return NvmeLoadStatus::CorruptPayload;
        file_size_out = static_cast<uint64_t>(st.st_size);
        if (file_size_out < kXep3Align || (file_size_out % kXep3Align) != 0) {
            return NvmeLoadStatus::SizeMismatch;
        }
        bool used_direct = false;
        int fd = open_read_fd(path, used_direct);
        if (fd < 0) return (errno == ENOENT) ? NvmeLoadStatus::NotFound : NvmeLoadStatus::IoError;

        nvme_prefix_detail::AlignedBuf page(kXep3Align);
        int rerr = 0;
        if (!nvme_prefix_detail::read_exact_fd(fd, page.ptr, kXep3Align, rerr)) {
            ::close(fd);
            if (used_direct && is_direct_unsupported_errno(rerr)) {
                switch_to_buffered(rerr);
                fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0) return NvmeLoadStatus::IoError;
                if (!nvme_prefix_detail::read_exact_fd(fd, page.ptr, kXep3Align, rerr)) {
                    ::close(fd);
                    return rerr ? NvmeLoadStatus::IoError : NvmeLoadStatus::SizeMismatch;
                }
            } else {
                return rerr ? NvmeLoadStatus::IoError : NvmeLoadStatus::SizeMismatch;
            }
        }
        if (!used_direct) (void)::posix_fadvise(fd, 0, kXep3Align, POSIX_FADV_DONTNEED);
        ::close(fd);

        std::memcpy(&hdr_out, page.ptr, sizeof(hdr_out));
        NvmeLoadStatus st_code = NvmeLoadStatus::Ok;
        validate_header_structure(hdr_out, file_size_out, st_code);
        return st_code;
    }

    void evict_lru_locked(uint64_t bytes_needed) {
        while (!index_.empty() && cur_disk_bytes_ + bytes_needed > cfg_.max_bytes) {
            auto victim_it = index_.begin();
            for (auto it = std::next(index_.begin()); it != index_.end(); ++it) {
                if (it->second.lru_tick < victim_it->second.lru_tick) {
                    victim_it = it;
                }
            }
            const IndexEntry victim = victim_it->second;
            ::unlink(victim.path.c_str());
            cur_disk_bytes_ = (cur_disk_bytes_ >= victim.disk_bytes)
                ? (cur_disk_bytes_ - victim.disk_bytes) : 0;
            remember_dropped_locked(DroppedRecord{
                victim.token_hash_64, victim.token_count, victim.has_mtp, victim.has_dflash,
                victim.gdn_state_dtype, "tier3_evicted_by_quota"});
            index_.erase(victim_it);
            tier3_evictions_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void startup_scan() {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::vector<std::pair<int64_t, IndexEntry>> discovered;

        for (const auto& dir_ent : fs::directory_iterator(cfg_.dir, ec)) {
            if (ec) break;
            const std::string name = dir_ent.path().filename().string();
            const std::string full = dir_ent.path().string();
            if (name.rfind(".tmp.", 0) == 0) {
                if (::unlink(full.c_str()) == 0) ++startup_tmp_cleaned_;
                continue;
            }
            if (name.size() <= 5 || name.substr(name.size() - 5) != ".xep3") continue;

            Xep3FileHeader hdr{};
            uint64_t file_size = 0;
            const NvmeLoadStatus st = read_header_only(full, hdr, file_size);
            if (st != NvmeLoadStatus::Ok) {
                // Structurally corrupt file: remove fail-closed.
                ::unlink(full.c_str());
                tier3_corrupt_rejects_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const Q4KvLayout file_layout{
                *q4_kv_quant_from_wire(hdr.kv_k_quant),
                *q4_kv_quant_from_wire(hdr.kv_v_quant)
            };
            // Leave valid files belonging to another model or KV layout untouched (fail-closed ignore).
            if (hdr.model_identity_hash != cfg_.model_identity_hash || file_layout != cfg_.kv_layout) {
                continue;
            }

            struct stat fst{};
            int64_t mtime_ns = 0;
            if (::stat(full.c_str(), &fst) == 0) {
                mtime_ns = static_cast<int64_t>(fst.st_mtim.tv_sec) * 1000000000LL +
                           static_cast<int64_t>(fst.st_mtim.tv_nsec);
            }
            IndexEntry ie;
            ie.key = name.substr(0, name.size() - 5);
            ie.path = full;
            ie.disk_bytes = hdr.disk_bytes;
            ie.payload_bytes = hdr.payload_bytes;
            ie.token_hash_64 = hdr.token_hash_64;
            ie.images_hash_64 = hdr.images_hash_64;
            ie.token_count = hdr.token_count;
            ie.image_count = hdr.image_count;
            ie.split_len = static_cast<int>(hdr.split_len);
            ie.has_mtp = (hdr.flags & kXep3FlagMtp) != 0;
            ie.mtp_next_token = nvme_prefix_detail::mtp_lookahead(hdr, file_layout);
            ie.has_dflash = (hdr.flags & kXep3FlagDFlash) != 0;
            ie.gdn_state_dtype = hdr.gdn_state_dtype == 1u ? GdnStateDtype::BF16 : GdnStateDtype::F32;
            ie.kv_layout = file_layout;
            ie.model_identity_hash = hdr.model_identity_hash;
            discovered.emplace_back(mtime_ns, std::move(ie));
        }

        // Oldest mtime gets smallest lru_tick so startup quota enforcement evicts oldest first.
        std::sort(discovered.begin(), discovered.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        std::lock_guard<std::mutex> lk(index_mu_);
        for (auto& [_, ie] : discovered) {
            if (ie.disk_bytes > cfg_.max_bytes) {
                ::unlink(ie.path.c_str());
                tier3_evictions_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            ie.lru_tick = ++lru_tick_;
            cur_disk_bytes_ += ie.disk_bytes;
            std::string k = ie.key;
            index_[std::move(k)] = std::move(ie);
        }
        evict_lru_locked(0);
    }

    bool write_entry_to_disk(const std::string& key, const Q4PrefixEntry& entry) {
        if (entry.tokens.empty() || entry.ranks.size() > kXep3MaxRanks) return false;
        if (entry.df_k_cache.size() != entry.df_v_cache.size()) return false;

        std::array<uint64_t, kXep3MaxRanks> rank_payload_bytes{};
        uint64_t payload_bytes = 0;
        uint32_t payload_crc = 0;
        try {
            nvme_prefix_detail::visit_entry_payload(
                entry,
                [&](const uint8_t* p, size_t n) {
                    payload_bytes += n;
                    payload_crc = xe_crc32c(p, n, payload_crc);
                },
                &rank_payload_bytes);
        } catch (const std::exception&) {
            return false;
        }

        const uint64_t disk_bytes = xep3_align_up(kXep3Align + payload_bytes);
        if (disk_bytes > cfg_.max_bytes) {
            tier3_oversized_refusals_.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(index_mu_);
            remember_dropped_locked(DroppedRecord{
                Q4PrefixCache::hash_prefix_tokens(entry.tokens.data(), entry.tokens.size()),
                static_cast<uint32_t>(entry.tokens.size()), entry.has_mtp, entry.has_dflash,
                entry.gdn_state_dtype, "tier3_spill_refused_oversized"});
            return false;
        }

        const uint64_t tok_hash = Q4PrefixCache::hash_prefix_tokens(entry.tokens.data(), entry.tokens.size());
        const uint64_t img_hash = nvme_prefix_detail::hash_images(entry.images);
        const uint64_t key_hash = nvme_prefix_detail::compute_entry_key_hash(
            cfg_.model_identity_hash, cfg_.kv_layout, entry.gdn_state_dtype,
            entry.has_mtp, entry.has_dflash, entry.split_len,
            static_cast<uint32_t>(entry.tokens.size()), tok_hash,
            static_cast<uint32_t>(entry.images.size()), img_hash, entry.mtp_next_token);

        Xep3FileHeader hdr{};
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.magic               = kXep3Magic;
        hdr.version             = kXep3Version;
        hdr.header_bytes        = static_cast<uint16_t>(kXep3Align);
        hdr.payload_bytes       = payload_bytes;
        hdr.disk_bytes          = disk_bytes;
        hdr.kv_k_quant          = q4_kv_quant_wire(cfg_.kv_layout.k_quant);
        hdr.kv_v_quant          = q4_kv_quant_wire(cfg_.kv_layout.v_quant);
        hdr.gdn_state_dtype     = (entry.gdn_state_dtype == GdnStateDtype::BF16) ? 1u : 0u;
        hdr.flags               = static_cast<uint8_t>((entry.has_mtp ? kXep3FlagMtp : 0u) |
                                                       (entry.has_dflash ? kXep3FlagDFlash : 0u));
        hdr.split_len           = static_cast<uint32_t>(entry.split_len);
        hdr.model_identity_hash = cfg_.model_identity_hash;
        hdr.token_count         = static_cast<uint32_t>(entry.tokens.size());
        hdr.image_count         = static_cast<uint32_t>(entry.images.size());
        hdr.token_hash_64       = tok_hash;
        hdr.tokens_bytes        = static_cast<uint64_t>(entry.tokens.size()) * sizeof(int32_t);
        hdr.rank_count          = static_cast<uint32_t>(entry.ranks.size());
        hdr.df_layer_count      = static_cast<uint32_t>(entry.df_k_cache.size());
        hdr.payload_crc32c      = payload_crc;
        hdr.entry_key_hash      = key_hash;
        hdr.images_hash_64      = img_hash;
        hdr.created_ns          = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        for (size_t r = 0; r < entry.ranks.size(); ++r) {
            const auto& rk = entry.ranks[r];
            hdr.ranks[r].len                = static_cast<uint32_t>(rk.len);
            hdr.ranks[r].has_mtp            = rk.has_mtp ? 1u : 0u;
            hdr.ranks[r].gdn_state_dtype    = (rk.gdn_state_dtype == GdnStateDtype::BF16) ? 1u : 0u;
            hdr.ranks[r].num_layers         = static_cast<uint16_t>(std::max(rk.S_state.size(), rk.k_cache.size()));
            hdr.ranks[r].rank_payload_bytes = rank_payload_bytes[r];
        }
        hdr.header_crc32c = nvme_prefix_detail::compute_header_crc32c(hdr);

        // Enforce LRU disk quota BEFORE writing so disk usage never exceeds max_bytes + 1 in-flight file.
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            auto existing = index_.find(key);
            if (existing != index_.end()) {
                // Already persisted on disk (e.g. re-evicted after promotion): just refresh LRU.
                existing->second.lru_tick = ++lru_tick_;
                return true;
            }
            evict_lru_locked(disk_bytes);
            if (cur_disk_bytes_ + disk_bytes > cfg_.max_bytes) return false;
        }

        const uint64_t seq = tmp_seq_.fetch_add(1, std::memory_order_relaxed);
        const std::string tmp_path = cfg_.dir + "/.tmp." + key + "." +
                                     std::to_string(::getpid()) + "." + std::to_string(seq);
        const std::string final_path = cfg_.dir + "/" + key + ".xep3";

        auto do_write_attempt = [&](bool& fallback_retry) -> bool {
            fallback_retry = false;
            bool used_direct = false;
            const int fd = open_write_fd(tmp_path, used_direct);
            if (fd < 0) return false;
            nvme_prefix_detail::AlignedFileWriter writer(fd, disk_bytes);
            writer.write(reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr));
            if (writer.ok()) {
                nvme_prefix_detail::visit_entry_payload(
                    entry, [&](const uint8_t* p, size_t n) { writer.write(p, n); });
            }
            const bool ok = writer.finish_aligned(cfg_.fsync_writes, !used_direct);
            const int werr = writer.last_errno();
            ::close(fd);
            if (!ok) {
                ::unlink(tmp_path.c_str());
                if (used_direct && is_direct_unsupported_errno(werr)) {
                    switch_to_buffered(werr);
                    fallback_retry = true;
                }
                return false;
            }
            return true;
        };

        bool retry = false;
        bool wrote = do_write_attempt(retry);
        if (!wrote && retry) {
            wrote = do_write_attempt(retry);
        }
        if (!wrote) {
            ::unlink(tmp_path.c_str());
            return false;
        }

        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(index_mu_);
            auto prev = index_.find(key);
            if (prev != index_.end()) {
                cur_disk_bytes_ = (cur_disk_bytes_ >= prev->second.disk_bytes)
                    ? (cur_disk_bytes_ - prev->second.disk_bytes) : 0;
            }
            IndexEntry ie;
            ie.key                 = key;
            ie.path                = final_path;
            ie.disk_bytes          = disk_bytes;
            ie.payload_bytes       = payload_bytes;
            ie.token_hash_64       = tok_hash;
            ie.images_hash_64      = img_hash;
            ie.token_count         = hdr.token_count;
            ie.image_count         = hdr.image_count;
            ie.split_len           = entry.split_len;
            ie.has_mtp             = entry.has_mtp;
            ie.mtp_next_token      = entry.mtp_next_token;
            ie.has_dflash          = entry.has_dflash;
            ie.gdn_state_dtype     = entry.gdn_state_dtype;
            ie.kv_layout           = cfg_.kv_layout;
            ie.model_identity_hash = cfg_.model_identity_hash;
            ie.lru_tick            = ++lru_tick_;
            cur_disk_bytes_ += disk_bytes;
            index_[key] = std::move(ie);
            forget_dropped_locked(tok_hash, hdr.token_count, entry.has_mtp, entry.has_dflash, entry.gdn_state_dtype);
            evict_lru_locked(0);
        }
        tier3_spills_.fetch_add(1, std::memory_order_relaxed);
        tier3_bytes_written_.fetch_add(disk_bytes, std::memory_order_relaxed);
        return true;
    }

    void writer_loop() {
        while (true) {
            PendingSpill job;
            {
                std::unique_lock<std::mutex> lk(queue_mu_);
                queue_cv_.wait(lk, [&] { return stopping_ || !pending_.empty(); });
                if (stopping_ && pending_.empty()) break;
                job = std::move(pending_.front());
                pending_.pop_front();
                in_flight_ = job;
                writing_ = true;
            }
            if (job.entry) {
                (void)write_entry_to_disk(job.key, *job.entry);
            }
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                in_flight_ = PendingSpill{};
                writing_ = false;
                if (pending_.empty()) flush_cv_.notify_all();
            }
        }
    }

    static bool match_in_memory_entry(const Q4PrefixEntry& e,
                                      const std::vector<int>& prompt,
                                      bool need_mtp, bool need_dflash, int req_split,
                                      std::span<const Qwen4ImageKey> requested,
                                      GdnStateDtype need_gdn_dtype,
                                      size_t min_len_exclusive) {
        if (e.gdn_state_dtype != need_gdn_dtype) return false;
        if (need_mtp && !e.matches_mtp(prompt)) return false;
        if (need_dflash && !e.has_dflash) return false;
        const size_t n = e.tokens.size();
        if (n == 0 || n >= prompt.size() || n <= min_len_exclusive) return false;
        if (!q4_split_compatible(static_cast<int>(n), e.split_len, req_split)) return false;
        return std::memcmp(e.tokens.data(), prompt.data(), n * sizeof(int32_t)) == 0 &&
               q4_match_prefix_images(e.images, requested, static_cast<int>(n), need_mtp);
    }

public:
    explicit NvmePrefixStore(NvmePrefixConfig cfg) : cfg_(std::move(cfg)) {
        q4_kv_layout_check(cfg_.kv_layout);
        if (cfg_.max_bytes < kXep3Align) {
            throw std::runtime_error("Fail-closed: NvmePrefixStore max_bytes must be >= 4096 bytes");
        }
        probe_dir_and_io_mode();
        startup_scan();
        writer_thread_ = std::thread([this] { writer_loop(); });
    }

    ~NvmePrefixStore() override {
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        if (writer_thread_.joinable()) writer_thread_.join();
    }

    NvmePrefixStore(const NvmePrefixStore&) = delete;
    NvmePrefixStore& operator=(const NvmePrefixStore&) = delete;

    const NvmePrefixConfig& config() const { return cfg_; }
    NvmeIoMode io_mode() const { return io_mode_.load(std::memory_order_relaxed); }
    uint64_t startup_tmp_cleaned() const { return startup_tmp_cleaned_; }

    std::string make_entry_key(const Q4PrefixEntry& entry) const {
        const uint64_t tok_hash = Q4PrefixCache::hash_prefix_tokens(entry.tokens.data(), entry.tokens.size());
        const uint64_t img_hash = nvme_prefix_detail::hash_images(entry.images);
        const uint64_t key_hash = nvme_prefix_detail::compute_entry_key_hash(
            cfg_.model_identity_hash, cfg_.kv_layout, entry.gdn_state_dtype,
            entry.has_mtp, entry.has_dflash, entry.split_len,
            static_cast<uint32_t>(entry.tokens.size()), tok_hash,
            static_cast<uint32_t>(entry.images.size()), img_hash, entry.mtp_next_token);
        return nvme_prefix_detail::hex_key_u64(key_hash, static_cast<uint32_t>(entry.tokens.size()));
    }

    std::string entry_path_for_key(const std::string& key) const {
        return cfg_.dir + "/" + key + ".xep3";
    }

    std::vector<std::string> list_indexed_paths() const {
        std::lock_guard<std::mutex> lk(index_mu_);
        std::vector<std::string> out;
        out.reserve(index_.size());
        for (const auto& [_, ie] : index_) out.push_back(ie.path);
        std::sort(out.begin(), out.end());
        return out;
    }

    // Fail-closed file load & verification. Checks magic, version, file size, header CRC32C,
    // model_identity_hash, kv_layout, gdn_state_dtype, full payload CRC32C, zero tail pad,
    // per-rank metadata, and optional exact token/image prefix match.
    std::shared_ptr<Q4PrefixEntry> load_entry_from_file(
        const std::string& path,
        GdnStateDtype expected_gdn_dtype,
        const std::vector<int>* expected_prompt = nullptr,
        std::span<const Qwen4ImageKey> expected_images = {},
        bool need_mtp = false,
        bool need_dflash = false,
        NvmeLoadStatus* status_out = nullptr,
        uint64_t* disk_bytes_out = nullptr) {
        auto fail = [&](NvmeLoadStatus st) -> std::shared_ptr<Q4PrefixEntry> {
            if (status_out) *status_out = st;
            return nullptr;
        };

        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) {
            return fail(errno == ENOENT ? NvmeLoadStatus::NotFound : NvmeLoadStatus::IoError);
        }
        if (!S_ISREG(st.st_mode)) return fail(NvmeLoadStatus::CorruptPayload);
        const uint64_t file_size = static_cast<uint64_t>(st.st_size);
        if (file_size < kXep3Align || (file_size % kXep3Align) != 0) {
            return fail(NvmeLoadStatus::SizeMismatch);
        }

        bool used_direct = false;
        int fd = open_read_fd(path, used_direct);
        if (fd < 0) return fail(errno == ENOENT ? NvmeLoadStatus::NotFound : NvmeLoadStatus::IoError);

        auto close_fd = [&](int f, bool was_direct) {
            if (f >= 0) {
                if (!was_direct) (void)::posix_fadvise(f, 0, 0, POSIX_FADV_DONTNEED);
                ::close(f);
            }
        };

        nvme_prefix_detail::AlignedBuf hdr_page(kXep3Align);
        int rerr = 0;
        if (!nvme_prefix_detail::read_exact_fd(fd, hdr_page.ptr, kXep3Align, rerr)) {
            close_fd(fd, used_direct);
            if (used_direct && is_direct_unsupported_errno(rerr)) {
                switch_to_buffered(rerr);
                used_direct = false;
                fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0) return fail(NvmeLoadStatus::IoError);
                if (!nvme_prefix_detail::read_exact_fd(fd, hdr_page.ptr, kXep3Align, rerr)) {
                    close_fd(fd, false);
                    return fail(rerr ? NvmeLoadStatus::IoError : NvmeLoadStatus::SizeMismatch);
                }
            } else {
                return fail(rerr ? NvmeLoadStatus::IoError : NvmeLoadStatus::SizeMismatch);
            }
        }

        Xep3FileHeader hdr{};
        std::memcpy(&hdr, hdr_page.ptr, sizeof(hdr));
        NvmeLoadStatus hdr_st = NvmeLoadStatus::Ok;
        if (!validate_header_structure(hdr, file_size, hdr_st)) {
            close_fd(fd, used_direct);
            return fail(hdr_st);
        }

        if (hdr.model_identity_hash != cfg_.model_identity_hash) {
            close_fd(fd, used_direct);
            return fail(NvmeLoadStatus::ModelIdentityMismatch);
        }
        const Q4KvLayout file_layout{
            *q4_kv_quant_from_wire(hdr.kv_k_quant),
            *q4_kv_quant_from_wire(hdr.kv_v_quant)
        };
        if (file_layout != cfg_.kv_layout) {
            close_fd(fd, used_direct);
            return fail(NvmeLoadStatus::KvLayoutMismatch);
        }
        const GdnStateDtype file_gdn = (hdr.gdn_state_dtype == 1u) ? GdnStateDtype::BF16 : GdnStateDtype::F32;
        if (file_gdn != expected_gdn_dtype) {
            close_fd(fd, used_direct);
            return fail(NvmeLoadStatus::GdnDtypeMismatch);
        }
        const bool file_mtp = (hdr.flags & kXep3FlagMtp) != 0;
        const bool file_dflash = (hdr.flags & kXep3FlagDFlash) != 0;
        if ((need_mtp && !file_mtp) || (need_dflash && !file_dflash)) {
            close_fd(fd, used_direct);
            return fail(NvmeLoadStatus::ModeMismatch);
        }

        nvme_prefix_detail::AlignedPayloadReader reader(fd, hdr.payload_bytes, hdr.disk_bytes - kXep3Align);
        auto entry = std::make_shared<Q4PrefixEntry>();
        entry->has_mtp = file_mtp;
        entry->mtp_next_token = nvme_prefix_detail::mtp_lookahead(hdr, file_layout);
        entry->has_dflash = file_dflash;
        entry->gdn_state_dtype = file_gdn;
        entry->split_len = static_cast<int>(hdr.split_len);

        // 1. Tokens
        entry->tokens.resize(hdr.token_count);
        if (!reader.read_bytes(reinterpret_cast<uint8_t*>(entry->tokens.data()),
                               static_cast<size_t>(hdr.tokens_bytes))) {
            close_fd(fd, used_direct);
            return fail(reader.io_failed() ? NvmeLoadStatus::IoError : NvmeLoadStatus::CorruptPayload);
        }
        // 2. Images
        if (hdr.image_count > 1024u) {
            close_fd(fd, used_direct);
            return fail(NvmeLoadStatus::CorruptPayload);
        }
        entry->images.resize(hdr.image_count);
        for (uint32_t i = 0; i < hdr.image_count; ++i) {
            auto& img = entry->images[i];
            if (!reader.read_bytes(img.digest.data(), img.digest.size()) ||
                !reader.read_i32(img.prompt_pos) ||
                !reader.read_i32(img.num_tokens) ||
                !reader.read_i32(img.grid_h) ||
                !reader.read_i32(img.grid_w)) {
                close_fd(fd, used_direct);
                return fail(reader.io_failed() ? NvmeLoadStatus::IoError : NvmeLoadStatus::CorruptPayload);
            }
        }
        // 3. Ranks
        entry->ranks.resize(hdr.rank_count);
        for (uint32_t r = 0; r < hdr.rank_count; ++r) {
            const uint64_t r_start = reader.consumed_payload();
            auto& rk = entry->ranks[r];
            uint32_t rk_len = 0;
            uint8_t rk_mtp = 0, rk_gdn = 0;
            uint16_t rk_res = 0;
            if (!reader.read_u32(rk_len) || !reader.read_u8(rk_mtp) ||
                !reader.read_u8(rk_gdn) || !reader.read_u16(rk_res) ||
                rk_res != 0 || rk_mtp > 1u || rk_gdn > 1u ||
                !reader.read_vec(rk.ple_conv_ring) ||
                !reader.read_vec_of_vecs(rk.S_state) ||
                !reader.read_vec_of_vecs(rk.conv_ring) ||
                !reader.read_vec_of_cow(rk.k_cache) ||
                !reader.read_vec_of_cow(rk.v_cache) ||
                !reader.read_vec_of_cow(rk.k_scale) ||
                !reader.read_vec_of_cow(rk.v_scale) ||
                !reader.read_vec_of_vecs(rk.k_sink) ||
                !reader.read_vec_of_vecs(rk.v_sink) ||
                !reader.read_vec_of_vecs(rk.idx_raw_k_ring) ||
                !reader.read_vec_of_cow(rk.idx_k_pool) ||
                !reader.read_cow(rk.mtp_k_cache) ||
                !reader.read_cow(rk.mtp_v_cache) ||
                !reader.read_cow(rk.mtp_k_scale) ||
                !reader.read_cow(rk.mtp_v_scale) ||
                !reader.read_vec(rk.mtp_k_sink) ||
                !reader.read_vec(rk.mtp_v_sink) ||
                !reader.read_vec(rk.mtp_idx_raw_k_ring) ||
                !reader.read_cow(rk.mtp_idx_k_pool)) {
                close_fd(fd, used_direct);
                return fail(reader.io_failed() ? NvmeLoadStatus::IoError : NvmeLoadStatus::CorruptPayload);
            }
            rk.len = static_cast<int>(rk_len);
            rk.has_mtp = (rk_mtp == 1u);
            rk.gdn_state_dtype = (rk_gdn == 1u) ? GdnStateDtype::BF16 : GdnStateDtype::F32;
            const uint64_t r_consumed = reader.consumed_payload() - r_start;
            if (rk_len != hdr.ranks[r].len || rk_mtp != hdr.ranks[r].has_mtp ||
                rk_gdn != hdr.ranks[r].gdn_state_dtype || rk.gdn_state_dtype != expected_gdn_dtype ||
                r_consumed != hdr.ranks[r].rank_payload_bytes) {
                close_fd(fd, used_direct);
                return fail(NvmeLoadStatus::CorruptPayload);
            }
        }
        // 4. DFlash KV
        if (!reader.read_vec_of_vecs(entry->df_k_cache) ||
            !reader.read_vec_of_vecs(entry->df_v_cache) ||
            entry->df_k_cache.size() != hdr.df_layer_count ||
            entry->df_v_cache.size() != hdr.df_layer_count) {
            close_fd(fd, used_direct);
            return fail(reader.io_failed() ? NvmeLoadStatus::IoError : NvmeLoadStatus::CorruptPayload);
        }

        // Verify exact payload length, zero alignment tail, and Castagnoli CRC32C!
        if (!reader.verify_zero_tail()) {
            close_fd(fd, used_direct);
            return fail(reader.io_failed() ? NvmeLoadStatus::IoError : NvmeLoadStatus::CorruptPayload);
        }
        close_fd(fd, used_direct);

        if (reader.crc32c() != hdr.payload_crc32c) {
            return fail(NvmeLoadStatus::PayloadCrcMismatch);
        }
        if (Q4PrefixCache::hash_prefix_tokens(entry->tokens.data(), entry->tokens.size()) != hdr.token_hash_64 ||
            nvme_prefix_detail::hash_images(entry->images) != hdr.images_hash_64) {
            return fail(NvmeLoadStatus::CorruptPayload);
        }
        if (need_mtp && (!expected_prompt || !entry->matches_mtp(*expected_prompt))) {
            return fail(NvmeLoadStatus::TokenMismatch);
        }
        if (expected_prompt != nullptr) {
            if (entry->tokens.size() >= expected_prompt->size() ||
                std::memcmp(entry->tokens.data(), expected_prompt->data(),
                            entry->tokens.size() * sizeof(int32_t)) != 0) {
                return fail(NvmeLoadStatus::TokenMismatch);
            }
            if (!q4_match_prefix_images(entry->images, expected_images,
                                        static_cast<int>(entry->tokens.size()), need_mtp)) {
                return fail(NvmeLoadStatus::ImageMismatch);
            }
        }

        entry->recompute_bytes();
        if (disk_bytes_out) *disk_bytes_out = hdr.disk_bytes;
        if (status_out) *status_out = NvmeLoadStatus::Ok;
        return entry;
    }

    // Async non-blocking spill enqueue (called when Tier-2 evicts a cold entry).
    bool spill(std::shared_ptr<const Q4PrefixEntry> entry) override {
        if (!entry || entry->tokens.empty() || entry->ranks.size() > kXep3MaxRanks) return false;
        uint64_t disk_bytes = 0;
        try {
            disk_bytes = nvme_prefix_detail::estimate_entry_disk_bytes(*entry);
        } catch (const std::exception&) {
            return false;
        }
        if (disk_bytes > cfg_.max_bytes) {
            tier3_oversized_refusals_.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(index_mu_);
            remember_dropped_locked(DroppedRecord{
                Q4PrefixCache::hash_prefix_tokens(entry->tokens.data(), entry->tokens.size()),
                static_cast<uint32_t>(entry->tokens.size()), entry->has_mtp, entry->has_dflash,
                entry->gdn_state_dtype, "tier3_spill_refused_oversized"});
            return false;
        }

        const std::string key = make_entry_key(*entry);
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            auto it = index_.find(key);
            if (it != index_.end()) {
                it->second.lru_tick = ++lru_tick_;
                return true;
            }
        }

        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            if (stopping_) return false;
            if (writing_ && in_flight_.key == key) return true;
            for (const auto& p : pending_) {
                if (p.key == key) return true;
            }
            if (pending_.size() >= cfg_.max_pending_spills) {
                pending_.pop_front();
            }
            pending_.push_back(PendingSpill{key, std::move(entry)});
        }
        queue_cv_.notify_one();
        return true;
    }

    bool spill_sync(std::shared_ptr<const Q4PrefixEntry> entry) {
        if (!spill(std::move(entry))) return false;
        flush();
        return true;
    }

    void flush() override {
        std::unique_lock<std::mutex> lk(queue_mu_);
        flush_cv_.wait(lk, [&] { return pending_.empty() && !writing_; });
    }

    std::shared_ptr<Q4PrefixEntry> find_and_load(
        const std::vector<int>& prompt, bool need_mtp, bool need_dflash, int req_split,
        std::span<const Qwen4ImageKey> requested, GdnStateDtype need_gdn_dtype,
        size_t min_len_exclusive) override {
        if (prompt.size() < 2) return nullptr;

        // 1. Check pending / in-flight queue first so there is zero visibility race window
        //    between Tier-2 eviction and background disk completion.
        std::shared_ptr<const Q4PrefixEntry> mem_best;
        size_t mem_best_len = min_len_exclusive;
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            auto consider = [&](const std::shared_ptr<const Q4PrefixEntry>& e) {
                if (e && match_in_memory_entry(*e, prompt, need_mtp, need_dflash, req_split,
                                               requested, need_gdn_dtype, mem_best_len)) {
                    mem_best_len = e->tokens.size();
                    mem_best = e;
                }
            };
            if (writing_) consider(in_flight_.entry);
            for (const auto& p : pending_) consider(p.entry);
        }

        // 2. Collect strictly longer on-disk candidates from metadata index (~128 B/entry).
        std::vector<IndexEntry> candidates;
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            for (const auto& [_, ie] : index_) {
                if (ie.model_identity_hash != cfg_.model_identity_hash) continue;
                if (ie.kv_layout != cfg_.kv_layout) continue;
                if (ie.gdn_state_dtype != need_gdn_dtype) continue;
                if (need_mtp && !ie.has_mtp) continue;
                if (need_dflash && !ie.has_dflash) continue;
                if (ie.token_count == 0 || ie.token_count >= prompt.size() || ie.token_count <= mem_best_len) continue;
                if (need_mtp && (ie.mtp_next_token < 0 || ie.mtp_next_token != prompt[ie.token_count])) continue;
                if (!q4_split_compatible(static_cast<int>(ie.token_count), ie.split_len, req_split)) continue;
                if (!q4_image_prefix_boundary(requested, static_cast<int>(ie.token_count), need_mtp)) continue;
                const auto req_imgs = q4_prefix_images(requested, static_cast<int>(ie.token_count));
                if (req_imgs.size() != ie.image_count || nvme_prefix_detail::hash_images(req_imgs) != ie.images_hash_64) {
                    continue;
                }
                candidates.push_back(ie);
            }
        }

        if (!candidates.empty()) {
            // Single O(N) pass to compute exact FNV-1a hashes at all unique candidate lengths.
            std::vector<uint32_t> lengths;
            lengths.reserve(candidates.size());
            for (const auto& c : candidates) lengths.push_back(c.token_count);
            std::sort(lengths.begin(), lengths.end());
            lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());

            std::unordered_map<uint32_t, uint64_t> prefix_hashes;
            prefix_hashes.reserve(lengths.size());
            uint64_t h = 1469598103934665603ULL;
            size_t li = 0;
            const uint32_t max_len = lengths.back();
            for (uint32_t i = 0; i < max_len; ++i) {
                h = (h ^ static_cast<uint32_t>(prompt[i])) * 1099511628211ULL;
                if (i + 1 == lengths[li]) {
                    prefix_hashes[lengths[li]] = h;
                    ++li;
                }
            }

            // Longest candidate first.
            std::sort(candidates.begin(), candidates.end(),
                      [](const IndexEntry& a, const IndexEntry& b) { return a.token_count > b.token_count; });

            for (const auto& cand : candidates) {
                const auto hit = prefix_hashes.find(cand.token_count);
                if (hit == prefix_hashes.end() || hit->second != cand.token_hash_64) continue;

                NvmeLoadStatus status = NvmeLoadStatus::Ok;
                uint64_t disk_bytes = 0;
                auto loaded = load_entry_from_file(cand.path, need_gdn_dtype, &prompt, requested,
                                                   need_mtp, need_dflash, &status, &disk_bytes);
                if (loaded) {
                    {
                        std::lock_guard<std::mutex> lk(index_mu_);
                        auto it = index_.find(cand.key);
                        if (it != index_.end()) it->second.lru_tick = ++lru_tick_;
                    }
                    tier3_hits_.fetch_add(1, std::memory_order_relaxed);
                    tier3_bytes_read_.fetch_add(disk_bytes, std::memory_order_relaxed);
                    return loaded;
                }

                // Fail-closed: unlink & remove corrupt/invalid files, never crash or DMA garbage.
                if (status != NvmeLoadStatus::TokenMismatch && status != NvmeLoadStatus::ImageMismatch) {
                    ::unlink(cand.path.c_str());
                    {
                        std::lock_guard<std::mutex> lk(index_mu_);
                        auto it = index_.find(cand.key);
                        if (it != index_.end()) {
                            cur_disk_bytes_ = (cur_disk_bytes_ >= it->second.disk_bytes)
                                ? (cur_disk_bytes_ - it->second.disk_bytes) : 0;
                            index_.erase(it);
                        }
                        remember_dropped_locked(DroppedRecord{
                            cand.token_hash_64, cand.token_count, cand.has_mtp, cand.has_dflash,
                            cand.gdn_state_dtype, "tier3_corrupt_rejected"});
                    }
                    tier3_corrupt_rejects_.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }

        if (mem_best) {
            tier3_hits_.fetch_add(1, std::memory_order_relaxed);
            return std::make_shared<Q4PrefixEntry>(*mem_best);
        }
        return nullptr;
    }

    bool diagnose_miss(const std::vector<int>& prompt, bool need_mtp, bool need_dflash, int req_split,
                       std::span<const Qwen4ImageKey> requested, GdnStateDtype need_gdn_dtype,
                       int best_ram_pos, int& out_miss_pos, std::string& out_reason) const override {
        if (prompt.empty()) return false;
        std::vector<IndexEntry> idx_copy;
        std::vector<DroppedRecord> drop_copy;
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            idx_copy.reserve(index_.size());
            for (const auto& [_, ie] : index_) idx_copy.push_back(ie);
            drop_copy = dropped_;
        }
        if (idx_copy.empty() && drop_copy.empty()) return false;

        std::vector<uint32_t> lengths;
        for (const auto& ie : idx_copy) {
            if (ie.token_count > 0 && ie.token_count <= prompt.size()) lengths.push_back(ie.token_count);
        }
        for (const auto& d : drop_copy) {
            if (d.token_count > 0 && d.token_count < prompt.size()) lengths.push_back(d.token_count);
        }
        if (lengths.empty()) return false;
        std::sort(lengths.begin(), lengths.end());
        lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());

        std::unordered_map<uint32_t, uint64_t> prefix_hashes;
        uint64_t h = 1469598103934665603ULL;
        size_t li = 0;
        const uint32_t max_len = lengths.back();
        for (uint32_t i = 0; i < max_len; ++i) {
            h = (h ^ static_cast<uint32_t>(prompt[i])) * 1099511628211ULL;
            if (i + 1 == lengths[li]) {
                prefix_hashes[lengths[li]] = h;
                ++li;
            }
        }

        int best_pos = best_ram_pos;
        std::string best_reason;
        bool found = false;

        for (const auto& ie : idx_copy) {
            if (ie.token_count == 0 || ie.token_count > prompt.size()) continue;
            if (static_cast<int>(ie.token_count) <= best_pos) continue;
            const auto it = prefix_hashes.find(ie.token_count);
            if (it == prefix_hashes.end() || it->second != ie.token_hash_64) continue;
            std::string r;
            if (ie.token_count == prompt.size()) {
                r = "tier3_prompt_shorter_than_cached";
            } else if (ie.gdn_state_dtype != need_gdn_dtype) {
                r = "tier3_mode_mismatch_gdn_sstate";
            } else if (need_mtp && !ie.has_mtp) {
                r = "tier3_mode_mismatch_mtp";
            } else if (need_mtp && (ie.mtp_next_token < 0 || ie.mtp_next_token != prompt[ie.token_count])) {
                r = ie.mtp_next_token < 0 ? "tier3_mtp_lookahead_missing" : "tier3_mtp_lookahead_mismatch";
            } else if (need_dflash && !ie.has_dflash) {
                r = "tier3_mode_mismatch_dflash";
            } else if (!q4_split_compatible(static_cast<int>(ie.token_count), ie.split_len, req_split)) {
                r = "tier3_split_mismatch";
            } else {
                const auto req_imgs = q4_prefix_images(requested, static_cast<int>(ie.token_count));
                if (!q4_image_prefix_boundary(requested, static_cast<int>(ie.token_count), need_mtp) ||
                    req_imgs.size() != ie.image_count ||
                    nvme_prefix_detail::hash_images(req_imgs) != ie.images_hash_64) {
                    r = "tier3_image_mismatch";
                }
            }
            if (!r.empty()) {
                best_pos = static_cast<int>(ie.token_count);
                best_reason = std::move(r);
                found = true;
            }
        }

        for (const auto& d : drop_copy) {
            if (d.token_count == 0 || d.token_count >= prompt.size()) continue;
            if (static_cast<int>(d.token_count) <= best_pos) continue;
            if (d.gdn_state_dtype != need_gdn_dtype) continue;
            if ((need_mtp && !d.has_mtp) || (need_dflash && !d.has_dflash)) continue;
            const auto it = prefix_hashes.find(d.token_count);
            if (it == prefix_hashes.end() || it->second != d.token_hash_64) continue;
            best_pos = static_cast<int>(d.token_count);
            best_reason = d.reason;
            found = true;
        }

        if (found) {
            out_miss_pos = best_pos;
            out_reason = std::move(best_reason);
        }
        return found;
    }

    Q4Tier3Stats stats() const override {
        Q4Tier3Stats s;
        s.tier3_hits               = tier3_hits_.load(std::memory_order_relaxed);
        s.tier3_spills             = tier3_spills_.load(std::memory_order_relaxed);
        s.tier3_bytes_read         = tier3_bytes_read_.load(std::memory_order_relaxed);
        s.tier3_bytes_written      = tier3_bytes_written_.load(std::memory_order_relaxed);
        s.tier3_corrupt_rejects    = tier3_corrupt_rejects_.load(std::memory_order_relaxed);
        s.tier3_evictions          = tier3_evictions_.load(std::memory_order_relaxed);
        s.tier3_oversized_refusals = tier3_oversized_refusals_.load(std::memory_order_relaxed);
        s.max_disk_bytes           = cfg_.max_bytes;
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            s.cur_disk_bytes = cur_disk_bytes_;
            s.entry_count    = index_.size();
        }
        return s;
    }

    void clear() override {
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            pending_.clear();
        }
        flush();
        std::lock_guard<std::mutex> lk(index_mu_);
        for (const auto& [_, ie] : index_) {
            ::unlink(ie.path.c_str());
        }
        index_.clear();
        dropped_.clear();
        cur_disk_bytes_ = 0;
    }
};

} // namespace xe2
