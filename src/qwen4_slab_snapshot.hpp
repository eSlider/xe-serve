// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Prototype-only 131K slab snapshot/handoff file (Q4SL131K v1).
//
// A baseline prefill process captures a complete Q4RankSnapshot after consuming the prompt and
// writes it here together with the prompt token ids and the full last-row prefill logits. A slab
// decode process loads the file, packs the 10 QSA layers' linear K/V/scale rows into the packed
// 4160-byte cold-store blocks, restores GDN/PLE/indexer state, and decodes from position len.
//
// The format is deliberately self-contained and fail-closed (magic, version, CRC32C header and
// payload, exact file size, geometry checks, canonical Q4CowBuf block lengths). It is a prototype
// bridge between two local processes; production in-server transition/prefix-cache integration
// stays out of scope.

#include "crc32c.hpp"
#include "qwen4_gdn_state.hpp"
#include "qwen4_kv_layout.hpp"
#include "qwen4_prefix_cache.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace xe2 {

static_assert(std::endian::native == std::endian::little,
              "Q4SL131K v1 payload assumes little-endian host byte order");

inline constexpr size_t kQ4SlabSnapshotHeaderBytes = 256;
inline constexpr uint32_t kQ4SlabSnapshotVersion = 1;

struct Q4SlabSnapshot {
    int max_seq = 0;
    int num_layers = 0;
    int state_layers = 0;
    int hidden_size = 0;
    int head_dim = 0;
    int num_kv_heads = 0;
    int vocab_size = 0;
    GdnStateDtype gdn_state_dtype = GdnStateDtype::F32;
    uint8_t kv_k_quant_wire = 0;
    uint8_t kv_v_quant_wire = 0;
    bool has_mtp = false;
    int token_count = 0;
    Q4RankSnapshot snap;
    std::vector<int32_t> tokens;
    std::vector<float> prefill_logits;
};

namespace slab_snapshot_detail {

inline void put_u32(std::array<uint8_t, kQ4SlabSnapshotHeaderBytes>& b, size_t off, uint32_t v) {
    b[off + 0] = static_cast<uint8_t>(v);
    b[off + 1] = static_cast<uint8_t>(v >> 8);
    b[off + 2] = static_cast<uint8_t>(v >> 16);
    b[off + 3] = static_cast<uint8_t>(v >> 24);
}

inline void put_u64(std::array<uint8_t, kQ4SlabSnapshotHeaderBytes>& b, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) b[off + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
}

inline uint32_t get_u32(const uint8_t* b, size_t off) {
    return static_cast<uint32_t>(b[off]) |
           (static_cast<uint32_t>(b[off + 1]) << 8) |
           (static_cast<uint32_t>(b[off + 2]) << 16) |
           (static_cast<uint32_t>(b[off + 3]) << 24);
}

inline uint64_t get_u64(const uint8_t* b, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(b[off + static_cast<size_t>(i)]) << (8 * i);
    return v;
}

inline void write_all_fd(int fd, const void* data, size_t n, const char* path) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("Fail-closed: Q4SL131K write failed on '" + std::string(path) +
                                     "': " + std::strerror(errno));
        }
        if (w == 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K zero-byte write on '" + std::string(path) + "'");
        }
        p += w;
        n -= static_cast<size_t>(w);
    }
}

inline void read_all_fd(int fd, void* data, size_t n, const char* path) {
    uint8_t* p = static_cast<uint8_t*>(data);
    while (n > 0) {
        const ssize_t r = ::read(fd, p, n);
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("Fail-closed: Q4SL131K read failed on '" + std::string(path) +
                                     "': " + std::strerror(errno));
        }
        if (r == 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K file is truncated: '" + std::string(path) + "'");
        }
        p += r;
        n -= static_cast<size_t>(r);
    }
}

struct CrcWriter {
    int fd;
    const char* path;
    uint32_t crc = 0;
    uint64_t bytes = 0;

    void write(const void* p, size_t n) {
        if (p == nullptr && n != 0) throw std::runtime_error("Fail-closed: Q4SL131K null write");
        if (n == 0) return;
        crc = xe_crc32c(static_cast<const uint8_t*>(p), n, crc);
        bytes += n;
        write_all_fd(fd, p, n, path);
    }
};

struct CrcReader {
    int fd;
    const char* path;
    uint64_t payload_bytes;
    uint32_t crc = 0;
    uint64_t bytes = 0;

    void read(void* p, size_t n) {
        if (p == nullptr && n != 0) throw std::runtime_error("Fail-closed: Q4SL131K null read");
        if (n == 0) return;
        if (n > payload_bytes || bytes > payload_bytes - n) {
            throw std::runtime_error("Fail-closed: Q4SL131K payload overruns header size");
        }
        read_all_fd(fd, p, n, path);
        crc = xe_crc32c(static_cast<const uint8_t*>(p), n, crc);
        bytes += n;
    }
};

inline void emit_u8(CrcWriter& w, uint8_t v) { w.write(&v, 1); }
inline void emit_u16(CrcWriter& w, uint16_t v) { w.write(&v, 2); }
inline void emit_u32(CrcWriter& w, uint32_t v) { w.write(&v, 4); }
inline void emit_u64(CrcWriter& w, uint64_t v) { w.write(&v, 8); }

inline uint8_t take_u8(CrcReader& r) {
    uint8_t v = 0;
    r.read(&v, 1);
    return v;
}
inline uint16_t take_u16(CrcReader& r) {
    uint16_t v = 0;
    r.read(&v, 2);
    return v;
}
inline uint32_t take_u32(CrcReader& r) {
    uint32_t v = 0;
    r.read(&v, 4);
    return v;
}
inline uint64_t take_u64(CrcReader& r) {
    uint64_t v = 0;
    r.read(&v, 8);
    return v;
}

template <typename SinkFn>
void visit_rank_snapshot_payload(const Q4RankSnapshot& rk, SinkFn&& sink) {
    auto u8 = [&](uint8_t v) { sink(&v, 1); };
    auto u16 = [&](uint16_t v) { sink(&v, 2); };
    auto u32 = [&](uint32_t v) { sink(&v, 4); };
    auto u64 = [&](uint64_t v) { sink(&v, 8); };
    auto vec = [&](const std::vector<uint8_t>& v) {
        u64(static_cast<uint64_t>(v.size()));
        if (!v.empty()) sink(v.data(), v.size());
    };
    auto vvec = [&](const std::vector<std::vector<uint8_t>>& vv) {
        u32(static_cast<uint32_t>(vv.size()));
        for (const auto& v : vv) vec(v);
    };
    auto cow = [&](const Q4CowBuf& cb) {
        u64(static_cast<uint64_t>(cb.block_bytes));
        u64(static_cast<uint64_t>(cb.total_bytes));
        size_t written = 0;
        for (const auto& blk : cb.blocks) {
            if (blk && !blk->empty()) {
                sink(blk->data(), blk->size());
                written += blk->size();
            }
        }
        if (written != cb.total_bytes) {
            throw std::runtime_error("Fail-closed: Q4SL131K Q4CowBuf total_bytes mismatch during serialization");
        }
    };
    auto vcow = [&](const std::vector<Q4CowBuf>& vc) {
        u32(static_cast<uint32_t>(vc.size()));
        for (const auto& cb : vc) cow(cb);
    };

    u32(static_cast<uint32_t>(rk.len));
    u8(rk.has_mtp ? 1u : 0u);
    u8(rk.gdn_state_dtype == GdnStateDtype::BF16 ? 1u : 0u);
    u16(0u);
    vec(rk.ple_conv_ring);
    vvec(rk.S_state);
    vvec(rk.conv_ring);
    vcow(rk.k_cache);
    vcow(rk.v_cache);
    vcow(rk.k_scale);
    vcow(rk.v_scale);
    vvec(rk.k_sink);
    vvec(rk.v_sink);
    vvec(rk.idx_raw_k_ring);
    vcow(rk.idx_k_pool);
    cow(rk.mtp_k_cache);
    cow(rk.mtp_v_cache);
    cow(rk.mtp_k_scale);
    cow(rk.mtp_v_scale);
    vec(rk.mtp_k_sink);
    vec(rk.mtp_v_sink);
    vec(rk.mtp_idx_raw_k_ring);
    cow(rk.mtp_idx_k_pool);
}

inline std::vector<uint8_t> read_vec(CrcReader& r) {
    const uint64_t n = take_u64(r);
    if (n > (1ULL << 32)) throw std::runtime_error("Fail-closed: Q4SL131K vector length out of range");
    std::vector<uint8_t> v(static_cast<size_t>(n));
    if (n != 0) r.read(v.data(), static_cast<size_t>(n));
    return v;
}

inline std::vector<std::vector<uint8_t>> read_vvec(CrcReader& r) {
    const uint32_t n = take_u32(r);
    if (n > 1024u) throw std::runtime_error("Fail-closed: Q4SL131K vector-of-vector count out of range");
    std::vector<std::vector<uint8_t>> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) out.push_back(read_vec(r));
    return out;
}

inline Q4CowBuf read_cow(CrcReader& r, const char* what) {
    Q4CowBuf cb;
    cb.block_bytes = static_cast<size_t>(take_u64(r));
    cb.total_bytes = static_cast<size_t>(take_u64(r));
    if (cb.total_bytes == 0) {
        if (cb.block_bytes != 0 && cb.block_bytes > (1ULL << 32))
            throw std::runtime_error(std::string("Fail-closed: Q4SL131K invalid empty Q4CowBuf ") + what);
        return cb;
    }
    const size_t step = (cb.block_bytes > 0) ? cb.block_bytes : cb.total_bytes;
    if (step == 0 || step > cb.total_bytes || step > (size_t)1 << 32) {
        throw std::runtime_error(std::string("Fail-closed: Q4SL131K invalid Q4CowBuf block_bytes ") + what);
    }
    const size_t nblocks = (cb.total_bytes + step - 1) / step;
    if (nblocks > 1000000) throw std::runtime_error(std::string("Fail-closed: Q4SL131K too many Q4CowBuf blocks ") + what);
    cb.blocks.reserve(nblocks);
    size_t left = cb.total_bytes;
    while (left > 0) {
        const size_t n = std::min(step, left);
        auto blk = std::make_shared<Q4PageBytes>(n);
        r.read(blk->data(), n);
        cb.blocks.push_back(std::move(blk));
        left -= n;
    }
    return cb;
}

inline std::vector<Q4CowBuf> read_vcow(CrcReader& r, const char* what) {
    const uint32_t n = take_u32(r);
    if (n > 1024u) throw std::runtime_error("Fail-closed: Q4SL131K vector-of-cow count out of range");
    std::vector<Q4CowBuf> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) out.push_back(read_cow(r, what));
    return out;
}

} // namespace slab_snapshot_detail

inline void save_q4_slab_snapshot(const std::string& path, const Q4SlabSnapshot& s) {
    using namespace slab_snapshot_detail;
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SL131K empty snapshot path");
    if (s.tokens.empty() || s.token_count != static_cast<int>(s.tokens.size()))
        throw std::runtime_error("Fail-closed: Q4SL131K token count mismatch on save");
    if (s.snap.len != static_cast<int>(s.tokens.size()))
        throw std::runtime_error("Fail-closed: Q4SL131K snapshot len/token count mismatch on save");
    if (s.snap.has_mtp || s.has_mtp)
        throw std::runtime_error("Fail-closed: Q4SL131K save does not support MTP state");
    if (static_cast<int>(s.prefill_logits.size()) != s.vocab_size || s.vocab_size <= 0)
        throw std::runtime_error("Fail-closed: Q4SL131K prefill logits count must equal vocab_size");

    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot create snapshot file '" + tmp + "': " + std::strerror(errno));
    }
    bool ok = false;
    bool fd_closed = false;
    try {
        std::array<uint8_t, kQ4SlabSnapshotHeaderBytes> hdr{};
        std::memcpy(hdr.data(), "Q4SL131K", 8);
        put_u32(hdr, 8, kQ4SlabSnapshotVersion);
        put_u32(hdr, 12, static_cast<uint32_t>(kQ4SlabSnapshotHeaderBytes));
        put_u32(hdr, 16, static_cast<uint32_t>(s.max_seq));
        put_u32(hdr, 20, static_cast<uint32_t>(s.num_layers));
        put_u32(hdr, 24, static_cast<uint32_t>(s.state_layers));
        put_u32(hdr, 28, static_cast<uint32_t>(s.hidden_size));
        put_u32(hdr, 32, static_cast<uint32_t>(s.head_dim));
        put_u32(hdr, 36, static_cast<uint32_t>(s.num_kv_heads));
        put_u32(hdr, 40, static_cast<uint32_t>(s.vocab_size));
        put_u32(hdr, 44, static_cast<uint32_t>(s.token_count));
        put_u32(hdr, 48, static_cast<uint32_t>(s.snap.len));
        hdr[52] = s.gdn_state_dtype == GdnStateDtype::BF16 ? 1u : 0u;
        hdr[53] = s.kv_k_quant_wire;
        hdr[54] = s.kv_v_quant_wire;
        hdr[55] = 0u; // has_mtp (unsupported in prototype)
        put_u32(hdr, 56, static_cast<uint32_t>(s.prefill_logits.size()));
        put_u32(hdr, 60, 1u); // flags: bit0 = full prefill logits present
        // Header is written once with placeholder payload metadata, then rewritten after the payload.
        write_all_fd(fd, hdr.data(), hdr.size(), tmp.c_str());

        CrcWriter w{fd, tmp.c_str(), 0, 0};
        emit_u64(w, static_cast<uint64_t>(s.tokens.size()));
        w.write(s.tokens.data(), s.tokens.size() * sizeof(int32_t));
        emit_u64(w, static_cast<uint64_t>(s.prefill_logits.size()));
        w.write(s.prefill_logits.data(), s.prefill_logits.size() * sizeof(float));
        visit_rank_snapshot_payload(s.snap, [&](const void* p, size_t n) { w.write(p, n); });
        if (w.bytes > (1ULL << 40)) throw std::runtime_error("Fail-closed: Q4SL131K snapshot too large");
        put_u64(hdr, 64, w.bytes);
        put_u32(hdr, 72, w.crc);
        put_u32(hdr, 76, 0u);
        put_u32(hdr, 76, xe_crc32c(hdr.data(), hdr.size(), 0));
        if (::lseek(fd, 0, SEEK_SET) != 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K seek failed: " + std::string(std::strerror(errno)));
        }
        write_all_fd(fd, hdr.data(), hdr.size(), tmp.c_str());
        if (::fsync(fd) != 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K fsync failed: " + std::string(std::strerror(errno)));
        }
        if (::close(fd) != 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K close failed: " + std::string(std::strerror(errno)));
        }
        fd_closed = true;
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K rename failed: " + std::string(std::strerror(errno)));
        }
        ok = true;
    } catch (...) {
        if (!ok) {
            if (!fd_closed) ::close(fd);
            ::unlink(tmp.c_str());
        }
        throw;
    }
}

inline Q4SlabSnapshot load_q4_slab_snapshot(const std::string& path) {
    using namespace slab_snapshot_detail;
    if (path.empty()) throw std::runtime_error("Fail-closed: Q4SL131K empty snapshot path");
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Fail-closed: cannot open snapshot file '" + path + "': " + std::strerror(errno));
    }
    try {
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K fstat failed: " + std::string(std::strerror(errno)));
        }
        if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kQ4SlabSnapshotHeaderBytes)) {
            throw std::runtime_error("Fail-closed: Q4SL131K snapshot file is not a regular complete file");
        }
        std::array<uint8_t, kQ4SlabSnapshotHeaderBytes> hdr{};
        read_all_fd(fd, hdr.data(), hdr.size(), path.c_str());
        if (std::memcmp(hdr.data(), "Q4SL131K", 8) != 0) {
            throw std::runtime_error("Fail-closed: Q4SL131K bad magic");
        }
        const uint32_t version = get_u32(hdr.data(), 8);
        const uint32_t header_bytes = get_u32(hdr.data(), 12);
        if (version != kQ4SlabSnapshotVersion) {
            throw std::runtime_error("Fail-closed: Q4SL131K unsupported version " + std::to_string(version));
        }
        if (header_bytes != kQ4SlabSnapshotHeaderBytes) {
            throw std::runtime_error("Fail-closed: Q4SL131K bad header size " + std::to_string(header_bytes));
        }
        const uint32_t stored_hcrc = get_u32(hdr.data(), 76);
        put_u32(hdr, 76, 0u);
        const uint32_t calc_hcrc = xe_crc32c(hdr.data(), hdr.size(), 0);
        if (stored_hcrc != calc_hcrc) {
            throw std::runtime_error("Fail-closed: Q4SL131K header CRC mismatch");
        }
        const uint64_t payload_bytes = get_u64(hdr.data(), 64);
        if (payload_bytes > (1ULL << 40) ||
            static_cast<uint64_t>(st.st_size) != static_cast<uint64_t>(kQ4SlabSnapshotHeaderBytes) + payload_bytes) {
            throw std::runtime_error("Fail-closed: Q4SL131K file size does not match header payload size");
        }
        const uint32_t payload_crc = get_u32(hdr.data(), 72);
        const uint32_t flags = get_u32(hdr.data(), 60);
        if ((flags & 1u) == 0u) throw std::runtime_error("Fail-closed: Q4SL131K snapshot lacks prefill logits");
        if ((flags & ~1u) != 0u) throw std::runtime_error("Fail-closed: Q4SL131K unknown header flags");
        if (hdr[55] != 0u) throw std::runtime_error("Fail-closed: Q4SL131K MTP snapshot is not supported");

        Q4SlabSnapshot out;
        out.max_seq = static_cast<int>(get_u32(hdr.data(), 16));
        out.num_layers = static_cast<int>(get_u32(hdr.data(), 20));
        out.state_layers = static_cast<int>(get_u32(hdr.data(), 24));
        out.hidden_size = static_cast<int>(get_u32(hdr.data(), 28));
        out.head_dim = static_cast<int>(get_u32(hdr.data(), 32));
        out.num_kv_heads = static_cast<int>(get_u32(hdr.data(), 36));
        out.vocab_size = static_cast<int>(get_u32(hdr.data(), 40));
        out.token_count = static_cast<int>(get_u32(hdr.data(), 44));
        const uint32_t snap_len = get_u32(hdr.data(), 48);
        out.gdn_state_dtype = hdr[52] == 1u ? GdnStateDtype::BF16 : GdnStateDtype::F32;
        if (hdr[52] > 1u) throw std::runtime_error("Fail-closed: Q4SL131K invalid GDN dtype");
        out.kv_k_quant_wire = hdr[53];
        out.kv_v_quant_wire = hdr[54];
        out.has_mtp = false;
        const uint32_t logits_count = get_u32(hdr.data(), 56);
        if (out.token_count <= 0 || out.token_count > 10000000 || snap_len != static_cast<uint32_t>(out.token_count))
            throw std::runtime_error("Fail-closed: Q4SL131K token/snapshot length mismatch");
        if (out.vocab_size <= 0 || logits_count != static_cast<uint32_t>(out.vocab_size))
            throw std::runtime_error("Fail-closed: Q4SL131K prefill logits count mismatch");

        CrcReader r{fd, path.c_str(), payload_bytes, 0, 0};
        const uint64_t tok_n = take_u64(r);
        if (tok_n != static_cast<uint64_t>(out.token_count)) {
            throw std::runtime_error("Fail-closed: Q4SL131K payload token count mismatch");
        }
        out.tokens.resize(static_cast<size_t>(tok_n));
        if (tok_n != 0) r.read(out.tokens.data(), static_cast<size_t>(tok_n) * sizeof(int32_t));
        const uint64_t logits_n = take_u64(r);
        if (logits_n != static_cast<uint64_t>(logits_count)) {
            throw std::runtime_error("Fail-closed: Q4SL131K payload logits count mismatch");
        }
        out.prefill_logits.resize(static_cast<size_t>(logits_n));
        if (logits_n != 0) r.read(out.prefill_logits.data(), static_cast<size_t>(logits_n) * sizeof(float));

        auto& rk = out.snap;
        rk.len = static_cast<int>(take_u32(r));
        rk.has_mtp = take_u8(r) != 0u;
        const uint8_t payload_gdn_dtype = take_u8(r);
        const uint16_t payload_reserved = take_u16(r);
        if (payload_reserved != 0u) throw std::runtime_error("Fail-closed: Q4SL131K rank payload reserved field non-zero");
        if (payload_gdn_dtype > 1u) throw std::runtime_error("Fail-closed: Q4SL131K rank payload GDN dtype invalid");
        rk.gdn_state_dtype = payload_gdn_dtype == 1u ? GdnStateDtype::BF16 : GdnStateDtype::F32;
        if (rk.gdn_state_dtype != out.gdn_state_dtype) {
            throw std::runtime_error("Fail-closed: Q4SL131K header/payload GDN dtype mismatch");
        }
        rk.ple_conv_ring = read_vec(r);
        rk.S_state = read_vvec(r);
        rk.conv_ring = read_vvec(r);
        rk.k_cache = read_vcow(r, "k_cache");
        rk.v_cache = read_vcow(r, "v_cache");
        rk.k_scale = read_vcow(r, "k_scale");
        rk.v_scale = read_vcow(r, "v_scale");
        rk.k_sink = read_vvec(r);
        rk.v_sink = read_vvec(r);
        rk.idx_raw_k_ring = read_vvec(r);
        rk.idx_k_pool = read_vcow(r, "idx_k_pool");
        rk.mtp_k_cache = read_cow(r, "mtp_k_cache");
        rk.mtp_v_cache = read_cow(r, "mtp_v_cache");
        rk.mtp_k_scale = read_cow(r, "mtp_k_scale");
        rk.mtp_v_scale = read_cow(r, "mtp_v_scale");
        rk.mtp_k_sink = read_vec(r);
        rk.mtp_v_sink = read_vec(r);
        rk.mtp_idx_raw_k_ring = read_vec(r);
        rk.mtp_idx_k_pool = read_cow(r, "mtp_idx_k_pool");

        if (r.bytes != payload_bytes || r.crc != payload_crc) {
            throw std::runtime_error("Fail-closed: Q4SL131K payload CRC/size mismatch");
        }
        if (rk.len != static_cast<int>(snap_len) || rk.len != out.token_count) {
            throw std::runtime_error("Fail-closed: Q4SL131K rank snapshot length mismatch");
        }
        if (rk.has_mtp) throw std::runtime_error("Fail-closed: Q4SL131K rank snapshot has MTP state");
        ::close(fd);
        return out;
    } catch (...) {
        ::close(fd);
        throw;
    }
}

} // namespace xe2
