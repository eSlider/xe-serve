// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "deepseek_v41_engram.hpp"
#include "cpu_cache_info.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace xe2 {

namespace fs = std::filesystem;

void DsEngramHash::hash(const int32_t* ids, int n, int start, std::vector<int64_t>& out) {
    if (start < 0 || (size_t)start > history.size()) throw std::runtime_error("Engram hash: positions must be contiguous");
    history.resize((size_t)start);
    for (int t = 0; t < n; ++t) {
        if (ids[t] < 0 || (size_t)ids[t] >= token_map.size()) throw std::runtime_error("Engram hash: token id out of range");
        history.push_back(token_map[(size_t)ids[t]]);
    }
    const int C = cols();
    out.assign((size_t)n * n_layers * C, 0);
    std::vector<int64_t> tok((size_t)max_ngram);
    for (int t = 0; t < n; ++t) {
        const int pos = start + t;
        bool blocked = false;
        for (int sh = 0; sh < max_ngram; ++sh) {
            blocked = blocked || pos < sh;   // DEAD tokens (image spans) never occur in the text path
            tok[(size_t)sh] = blocked ? pad_id : history[(size_t)(pos - sh)];
        }
        for (int l = 0; l < n_layers; ++l) {
            const int64_t* mul = &multipliers[(size_t)l * max_ngram];
            // torch int64 arithmetic: products wrap modulo 2^64 (done in uint64, where wrapping is defined) and `%`
            // is a floor modulo, non-negative for a positive prime even when the wrapped value is negative
            uint64_t rolling = (uint64_t)tok[0] * (uint64_t)mul[0];
            for (int i = 1; i < max_ngram; ++i) {
                rolling ^= (uint64_t)tok[(size_t)i] * (uint64_t)mul[i];
                const int64_t sr = (int64_t)rolling;
                for (int h = 0; h < n_heads; ++h) {
                    const int64_t p = primes[((size_t)l * (max_ngram - 1) + (i - 1)) * n_heads + h];
                    const int c = (i - 1) * n_heads + h;
                    int64_t r = sr % p;
                    if (r < 0) r += p;
                    out[((size_t)t * n_layers + l) * C + c] = r + offsets[(size_t)l * C + c];
                }
            }
        }
    }
}

std::string ds_engram_lm4_filename(int layer_id) { return "engram_layer_" + std::to_string(layer_id) + "_lm4.bin"; }

DsEngramLm4Header ds_engram_lm4_check_header(const uint8_t* bytes, uint64_t file_bytes, int64_t expected_rows,
                                             int layer_id, const std::string& path) {
    DsEngramLm4Header h;
    std::memcpy(&h, bytes, sizeof(h));
    auto bad = [&](const std::string& why) { return std::runtime_error("Fail-closed: LM4 Engram table " + path + ": " + why); };
    if (std::memcmp(h.magic, "XEDSLM4\0", 8) != 0) throw bad("bad magic (expected \"XEDSLM4\\0\")");
    if (h.version != 1) throw bad("unsupported version " + std::to_string(h.version));
    if (h.format != 1) throw bad("unsupported format " + std::to_string(h.format) + " (only 1 = LM4_E8M0_ROW256)");
    if (h.row_dim != 256 || h.row_bytes != 136 || h.block_size != 32) throw bad("row_dim / row_bytes / block_size must be 256 / 136 / 32");
    if ((int)h.layer_id != layer_id) throw bad("layer_id " + std::to_string(h.layer_id) + " but the file is used for layer " + std::to_string(layer_id));
    if ((int64_t)h.num_rows != expected_rows) throw bad("num_rows " + std::to_string(h.num_rows) + " != engram_num_embeddings " + std::to_string(expected_rows));
    if (h.nibble_order != 0 || h.reserved0 != 0) throw bad("nibble_order and reserved0 must be 0");
    if (h.data_offset != sizeof(DsEngramLm4Header)) throw bad("data_offset must be 4096");
    for (uint8_t b : h.reserved) if (b) throw bad("reserved header bytes must be zero");
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(h.centroids[i])) throw bad("centroid " + std::to_string(i) + " is not finite");
        if (i && !(h.centroids[i] > h.centroids[i - 1])) throw bad("centroids must be strictly ascending");
    }
    const uint64_t want = h.data_offset + h.num_rows * (uint64_t)h.row_bytes;
    if (file_bytes != want) throw bad("file is " + std::to_string(file_bytes) + " bytes, header implies " + std::to_string(want));
    return h;
}

static int open_or_throw(const std::string& path, int flags, bool allow_fail) {
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0 && !allow_fail) throw std::runtime_error("Engram: cannot open " + path + ": " + std::strerror(errno));
    return fd;
}

DsEngramStore::DsEngramStore(const std::vector<const SafetensorsStore*>& stores, const std::vector<std::string>& dirs,
                             const std::vector<int>& layers, const std::vector<int64_t>& rows_per_layer,
                             DsEngramFormat fmt, size_t cache_rows, int threads)
    : cap_(std::max<size_t>(cache_rows, 1024)) {
    if (layers.size() != rows_per_layer.size()) throw std::invalid_argument("Engram: layer / row count mismatch");
    for (size_t i = 0; i < layers.size(); ++i) {
        const int L = layers[i];
        const std::string wn = "layers." + std::to_string(L) + ".engram.embed.weight";
        const std::string sn = "layers." + std::to_string(L) + ".engram.embed.scale";
        const SafetensorsStore* ws = nullptr;
        const SafetensorsStore* ss = nullptr;
        for (const auto* st : stores) {
            if (!ws && st->has(wn)) ws = st;
            if (!ss && st->has(sn)) ss = st;
        }
        std::string lm4;
        for (const auto& d : dirs) {
            const fs::path p = fs::path(d) / ds_engram_lm4_filename(L);
            if (fs::exists(p)) { lm4 = p.string(); break; }   // exists() follows symlinks
        }
        const bool have_fp8 = ws || ss, have_lm4 = !lm4.empty();
        DsEngramFormat use = fmt;
        if (use == DsEngramFormat::Auto) {
            if (have_fp8 && have_lm4)
                throw std::runtime_error("Fail-closed: Engram layer " + std::to_string(L) + " has both FP8 tensors and " + lm4 +
                                         "; choose one with --engram-format fp8|lm4");
            use = have_lm4 ? DsEngramFormat::Lm4 : DsEngramFormat::Fp8;
        }
        Table t;
        t.layer = L;
        t.fmt = use;
        if (use == DsEngramFormat::Fp8) {
            if (!ws || !ss) throw std::runtime_error("Fail-closed: Engram table " + wn + " (or its scale) not found in the model or --engram-dir directories" +
                                                     std::string(have_lm4 ? " (an LM4 file exists: use --engram-format lm4)" : ""));
            const auto& w = ws->get(wn);
            const auto& s = ss->get(sn);
            if (w.dtype != "F8_E4M3" || s.dtype != "F8_E8M0")
                throw std::runtime_error("Fail-closed: Engram table " + wn + " must be F8_E4M3 rows + F8_E8M0 scales (got " + w.dtype + " / " + s.dtype + ")");
            if (w.shape.size() != 2 || w.shape[1] != kFp8RowBytes || s.shape.size() != 2 || s.shape[1] != kScaleBytes ||
                w.shape[0] != s.shape[0] || w.shape[0] != rows_per_layer[i])
                throw std::runtime_error("Fail-closed: Engram table " + wn + " must be [engram_num_embeddings, 256] + [engram_num_embeddings, 8]");
            t.rows = w.shape[0];
            t.payload = kFp8RowBytes;
            t.w_off = w.file_off;
            t.s_off = s.file_off;
            const std::string& wp = ws->file_path(w.file_idx);
            const std::string& sp = ss->file_path(s.file_idx);
            t.where = wp == sp ? wp : wp + " + " + sp;
            t.fd_buf = open_or_throw(wp, O_RDONLY, false);
            owned_fds_.push_back(t.fd_buf);
            t.fd_dir = open_or_throw(wp, O_RDONLY | O_DIRECT, true);
            if (t.fd_dir >= 0) owned_fds_.push_back(t.fd_dir);
            t.sfd_buf = open_or_throw(sp, O_RDONLY, false);
            owned_fds_.push_back(t.sfd_buf);
            t.sfd_dir = open_or_throw(sp, O_RDONLY | O_DIRECT, true);
            if (t.sfd_dir >= 0) owned_fds_.push_back(t.sfd_dir);
            direct_ = direct_ && t.fd_dir >= 0 && t.sfd_dir >= 0;
        } else {
            if (!have_lm4) throw std::runtime_error("Fail-closed: --engram-format lm4 but " + ds_engram_lm4_filename(L) + " is in none of the searched directories");
            t.fd_buf = open_or_throw(lm4, O_RDONLY, false);
            owned_fds_.push_back(t.fd_buf);
            struct stat sb{};
            if (::fstat(t.fd_buf, &sb) != 0) throw std::runtime_error("Engram: cannot stat " + lm4);
            uint8_t hdr[sizeof(DsEngramLm4Header)];
            if (::pread(t.fd_buf, hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) throw std::runtime_error("Fail-closed: LM4 Engram table " + lm4 + " is shorter than its header");
            const DsEngramLm4Header h = ds_engram_lm4_check_header(hdr, (uint64_t)sb.st_size, rows_per_layer[i], L, lm4);
            t.rows = (int64_t)h.num_rows;
            t.payload = kLm4RowBytes;
            t.w_off = h.data_offset;
            std::memcpy(t.centroids, h.centroids, sizeof(t.centroids));
            t.where = lm4;
            t.fd_dir = open_or_throw(lm4, O_RDONLY | O_DIRECT, true);
            if (t.fd_dir >= 0) owned_fds_.push_back(t.fd_dir);
            direct_ = direct_ && t.fd_dir >= 0;
        }
        tables_.push_back(t);
    }
    cache_.resize(cap_ * kSlot);
    key_of_.assign(cap_, std::numeric_limits<uint64_t>::max());
    stamp_.assign(cap_, 0);
    where_.reserve(cap_ * 2);
    const size_t l3_rows = cpu_cache_info().recommended_engram_l3_hot_rows(sizeof(L3HotSlot));
    if (l3_rows > 0) {
        // Cap to power-of-2 <= min(cap_, l3_rows) so the direct-mapped front-cache stays resident in 3D V-Cache.
        size_t p2 = 1;
        while ((p2 << 1) <= std::min(cap_, l3_rows)) p2 <<= 1;
        if (p2 >= 1024) {
            l3_hot_.resize(p2);
            l3_mask_ = p2 - 1;
        }
    }
    pool_ = std::make_unique<MoePreadPool>(std::max(1, threads));
}

DsEngramStore::~DsEngramStore() {
    pool_.reset();
    for (int fd : owned_fds_) ::close(fd);
}

uint32_t DsEngramStore::take_slot() {
    if (next_free_ < cap_) return (uint32_t)next_free_++;
    // evict the least recently used row of a sampled window (keeps eviction O(1) amortised)
    size_t best = 0;
    uint64_t bs = std::numeric_limits<uint64_t>::max();
    const size_t window = std::min<size_t>(cap_, 64);
    const size_t start = (size_t)(clock_ * 2654435761ull) % cap_;
    for (size_t i = 0; i < window; ++i) {
        const size_t s = (start + i) % cap_;
        if (stamp_[s] < bs) { bs = stamp_[s]; best = s; }
    }
    if (bs >= clock_) {   // every sampled row is used by this call: find any older row
        bs = std::numeric_limits<uint64_t>::max();
        for (size_t s = 0; s < cap_; ++s) if (stamp_[s] < bs) { bs = stamp_[s]; best = s; }
        if (bs >= clock_) throw std::runtime_error("Fail-closed: Engram row cache smaller than one forward call's distinct rows");
    }
    where_.erase(key_of_[best]);
    key_of_[best] = std::numeric_limits<uint64_t>::max();
    return (uint32_t)best;
}

static MoePreadPool::Job row_job(int fd_dir, int fd_buf, uint64_t off, size_t need, uint8_t* dst) {
    MoePreadPool::Job j;
    if (fd_dir >= 0) {
        const uint64_t a = off & ~(uint64_t)(kMoeIoAlign - 1);
        j.fd = fd_dir;
        j.fd_buf = fd_buf;
        j.direct = true;
        j.off = a;
        j.skew = (size_t)(off - a);
        j.len = moe_align_up(j.skew + need);
        j.dst = nullptr;
        j.copy_to = dst - j.skew;
    } else {
        j.fd = fd_buf;
        j.off = off;
        j.len = need;
        j.dst = dst;
    }
    j.need = need;
    return j;
}

static inline size_t l3_hot_index(uint64_t key, size_t mask) noexcept {
    return (size_t)((key * 0x9E3779B97F4A7C15ull) >> 32) & mask;
}

void DsEngramStore::fetch(int li, const int64_t* rows, size_t n, uint8_t* codes, uint8_t* scales) {
    const Table& t = tables_.at((size_t)li);
    const size_t pb = (size_t)t.payload;
    const bool use_l3 = !l3_hot_.empty();
    std::vector<MoePreadPool::Job> jobs;
    std::vector<std::pair<size_t, uint32_t>> fill;   // (output index, slot)
    std::unordered_map<uint64_t, uint32_t> pending;  // misses already queued in this call
    ++clock_;
    for (size_t i = 0; i < n; ++i) {
        const int64_t r = rows[i];
        if (r < 0 || r >= t.rows) throw std::runtime_error("Engram: hashed row out of range");
        const uint64_t key = ((uint64_t)li << 40) | (uint64_t)r;
        if (use_l3) {
            const L3HotSlot& hs = l3_hot_[l3_hot_index(key, l3_mask_)];
            if (hs.key == key) {
                std::memcpy(codes + i * pb, hs.data, pb);
                std::memcpy(scales + i * kScaleBytes, hs.data + pb, kScaleBytes);
                ++hits_;
                ++l3_hits_;
                continue;
            }
        }
        auto it = where_.find(key);
        if (it != where_.end()) {
            stamp_[it->second] = clock_;
            ++hits_;
            fill.push_back({i, it->second});
            continue;
        }
        auto pit = pending.find(key);
        if (pit != pending.end()) { fill.push_back({i, pit->second}); continue; }
        const uint32_t s = take_slot();
        stamp_[s] = clock_;   // a slot reused within one call would be overwritten before it is copied out
        key_of_[s] = key;
        where_[key] = s;
        pending[key] = s;
        ++misses_;
        uint8_t* dst = cache_.data() + (size_t)s * kSlot;   // [payload][8 scales]
        if (t.fmt == DsEngramFormat::Lm4) {
            jobs.push_back(row_job(t.fd_dir, t.fd_buf, t.w_off + (uint64_t)r * (pb + kScaleBytes), pb + kScaleBytes, dst));
        } else {
            jobs.push_back(row_job(t.fd_dir, t.fd_buf, t.w_off + (uint64_t)r * pb, pb, dst));
            jobs.push_back(row_job(t.sfd_dir, t.sfd_buf, t.s_off + (uint64_t)r * kScaleBytes, kScaleBytes, dst + pb));
        }
        fill.push_back({i, s});
    }
    if (!jobs.empty()) pool_->run(jobs);
    for (const auto& [i, s] : fill) {
        const uint8_t* src = cache_.data() + (size_t)s * kSlot;
        std::memcpy(codes + i * pb, src, pb);
        std::memcpy(scales + i * kScaleBytes, src + pb, kScaleBytes);
        if (use_l3) {
            const uint64_t key = key_of_[s];
            L3HotSlot& hs = l3_hot_[l3_hot_index(key, l3_mask_)];
            hs.key = key;
            std::memcpy(hs.data, src, pb + kScaleBytes);
        }
    }
}

std::string DsEngramStore::describe() const {
    std::string s = "engram: ";
    for (const auto& t : tables_)
        s += "L" + std::to_string(t.layer) + "=" + (t.fmt == DsEngramFormat::Lm4 ? "LM4" : "FP8") + " ";
    s += "RAM row cache " + std::to_string(cap_) + " rows (" + std::to_string(cap_ * kSlot >> 20) + " MiB)";
    if (!l3_hot_.empty()) {
        s += " + L3-hot " + std::to_string(l3_hot_.size()) + " rows (" +
             std::to_string((l3_hot_.size() * sizeof(L3HotSlot)) >> 20) + " MiB)";
    }
    s += ", io=" + std::string(direct_ ? "O_DIRECT" : "buffered");
    return s;
}

struct DsEngramPrefetch::Impl {
    DsEngramStore* store = nullptr;
    std::vector<Layer> layers;
    const int64_t* rows = nullptr;
    int n_tokens = 0, n_layers = 0, cols = 0, tile = 0;
    mutable std::mutex m;
    std::condition_variable cv;
    std::vector<size_t> done;   // per layers[] entry
    bool stop = false, finished = false;
    std::exception_ptr err;
    std::thread worker;

    bool stopped() {
        std::lock_guard<std::mutex> g(m);
        return stop;
    }

    void run() {
        try {
            std::vector<int64_t> r;
            for (size_t sl = 0; sl < layers.size(); ++sl) {
                const Layer& L = layers[sl];
                const size_t pb = (size_t)store->table(L.li).payload;
                for (int t0 = 0; t0 < n_tokens; t0 += tile) {
                    if (stopped()) return;
                    const int nt = std::min(tile, n_tokens - t0);
                    const size_t nrows = (size_t)nt * (size_t)cols;
                    r.resize(nrows);
                    for (int t = 0; t < nt; ++t)
                        for (int j = 0; j < cols; ++j)
                            r[(size_t)t * (size_t)cols + (size_t)j] =
                                rows[((size_t)(t0 + t) * (size_t)n_layers + (size_t)L.li) * (size_t)cols + (size_t)j];
                    const size_t row0 = (size_t)t0 * (size_t)cols;
                    store->fetch(L.li, r.data(), nrows, L.codes + row0 * pb,
                                 L.scales + row0 * DsEngramStore::kScaleBytes);
                    {
                        std::lock_guard<std::mutex> g(m);
                        done[sl] = row0 + nrows;
                    }
                    cv.notify_all();
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> g(m);
            err = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> g(m);
            finished = true;
        }
        cv.notify_all();
    }
};

DsEngramPrefetch::DsEngramPrefetch(DsEngramStore& store, std::vector<Layer> layers, const int64_t* rows, int n_tokens,
                                   int n_layers, int cols, int tile_tokens)
    : impl_(std::make_unique<Impl>()), row_count_((size_t)(n_tokens > 0 ? n_tokens : 0) * (size_t)(cols > 0 ? cols : 0)) {
    if (rows == nullptr) throw std::invalid_argument("DsEngramPrefetch: null rows");
    if (n_tokens < 0 || n_layers <= 0 || cols <= 0 || tile_tokens <= 0)
        throw std::invalid_argument("DsEngramPrefetch: invalid geometry");
    if (layers.empty()) throw std::invalid_argument("DsEngramPrefetch: no layers");
    for (const Layer& L : layers) {
        if (L.li < 0 || L.li >= n_layers)
            throw std::invalid_argument("DsEngramPrefetch: layer index " + std::to_string(L.li) + " out of range");
        if (L.codes == nullptr || L.scales == nullptr)
            throw std::invalid_argument("DsEngramPrefetch: layer " + std::to_string(L.li) + " has no staging buffer");
        (void)store.table(L.li);   // fail closed on an unknown layer before the worker starts
    }
    Impl& s = *impl_;
    s.store = &store;
    s.layers = std::move(layers);
    s.rows = rows;
    s.n_tokens = n_tokens;
    s.n_layers = n_layers;
    s.cols = cols;
    s.tile = tile_tokens;
    s.done.assign(s.layers.size(), 0);
    Impl* raw = impl_.get();
    s.worker = std::thread([raw] { raw->run(); });
}

DsEngramPrefetch::~DsEngramPrefetch() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> g(impl_->m);
        impl_->stop = true;
    }
    impl_->cv.notify_all();
    if (impl_->worker.joinable()) impl_->worker.join();
}

void DsEngramPrefetch::wait_rows(int li, size_t row_end) {
    Impl& s = *impl_;
    if (row_end > row_count_) throw std::runtime_error("Engram prefetch: row range exceeds the call");
    size_t sl = s.layers.size();
    for (size_t i = 0; i < s.layers.size(); ++i)
        if (s.layers[i].li == li) { sl = i; break; }
    if (sl == s.layers.size())
        throw std::runtime_error("Engram prefetch: engram layer " + std::to_string(li) + " was not requested");
    std::unique_lock<std::mutex> lk(s.m);
    s.cv.wait(lk, [&] { return s.done[sl] >= row_end || s.finished || s.stop; });
    if (s.err) std::rethrow_exception(s.err);
    if (s.done[sl] < row_end)
        throw std::runtime_error("Engram prefetch: worker stopped before the requested rows were fetched");
}

size_t DsEngramPrefetch::done_rows(int li) const {
    const Impl& s = *impl_;
    for (size_t i = 0; i < s.layers.size(); ++i)
        if (s.layers[i].li == li) {
            std::lock_guard<std::mutex> g(s.m);
            return s.done[i];
        }
    return 0;
}

} // namespace xe2
