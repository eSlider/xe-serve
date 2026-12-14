// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "http_server.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <sstream>

namespace xe2 {

class HttpMetricsRegistry {
    struct Totals {
        uint64_t prompt = 0, cached = 0, prefilled = 0, generated = 0, decoded = 0;
        uint64_t drafted = 0, accepted = 0;
        uint64_t live = 0, snapshot = 0, miss = 0;
        double prefill_seconds = 0, decode_seconds = 0;
    };

    std::atomic<uint64_t> running_{0}, waiting_{0};
    std::atomic<uint64_t> live_generated_{0};
    std::atomic<uint64_t> failed_{0};
    mutable std::mutex totals_mu_;
    Totals totals_;
    std::function<uint64_t()> cache_bytes_;
    std::function<Q4CaptureRefusalStats()> cache_refusals_;
    std::function<uint64_t()> kv_pool_exhausted_;
    std::shared_ptr<const QueueWaitStats> queue_wait_;

    static double seconds(double milliseconds) {
        return std::isfinite(milliseconds) && milliseconds > 0 ? milliseconds / 1000.0 : 0.0;
    }

public:
    explicit HttpMetricsRegistry(std::function<uint64_t()> cache_bytes = {},
                                 std::function<Q4CaptureRefusalStats()> cache_refusals = {},
                                 std::function<uint64_t()> kv_pool_exhausted = {},
                                 std::shared_ptr<const QueueWaitStats> queue_wait = {})
        : cache_bytes_(std::move(cache_bytes)), cache_refusals_(std::move(cache_refusals)),
          kv_pool_exhausted_(std::move(kv_pool_exhausted)), queue_wait_(std::move(queue_wait)) {}

    class Request {
        std::shared_ptr<HttpMetricsRegistry> metrics_;
        std::atomic<bool> running_{false};
    public:
        explicit Request(std::shared_ptr<HttpMetricsRegistry> registry) : metrics_(std::move(registry)) {
            ++metrics_->waiting_;
        }
        Request(const Request&) = delete;
        Request& operator=(const Request&) = delete;
        void start() {
            if (running_.exchange(true)) return;
            --metrics_->waiting_;
            ++metrics_->running_;
        }
        ~Request() {
            if (running_) --metrics_->running_;
            else --metrics_->waiting_;
        }
    };

    void record_live_token() {
        live_generated_.fetch_add(1, std::memory_order_relaxed);
    }

    // A request that ended with a backend error (HTTP 500, or an error event inside a stream that
    // already answered 200). Counted so a failure that a stream hides from the status code is still visible.
    void record_failure() {
        failed_.fetch_add(1, std::memory_order_relaxed);
    }

    void record(const GenerateStats& s) {
        const int prompt = std::max(0, s.prompt_tokens);
        const int cached = std::clamp(s.cached_tokens, 0, prompt);
        const int generated = std::max(0, s.completion_tokens);
        const int decoded = s.decode_tokens();
        const int drafted = std::max(0, s.spec_drafted);
        std::lock_guard lock(totals_mu_);
        totals_.prompt += prompt;
        totals_.cached += cached;
        totals_.prefilled += std::clamp(s.prefill_tokens, 0, prompt - cached);
        totals_.generated += generated;
        totals_.decoded += decoded;
        totals_.drafted += drafted;
        totals_.accepted += std::clamp(s.spec_accepted, 0, drafted);
        totals_.prefill_seconds += seconds(s.prefill_ms);
        if (decoded > 0) totals_.decode_seconds += seconds(s.decode_ms);
        switch (s.prefix_result) {
            case PrefixCacheResult::Disabled: break;
            case PrefixCacheResult::Live: ++totals_.live; break;
            case PrefixCacheResult::Snapshot: ++totals_.snapshot; break;
            case PrefixCacheResult::Miss: ++totals_.miss; break;
        }
    }

    std::string prometheus(const responses::ResponseHistory::Stats& history = {},
                           const Qwen4ImageCache::Stats& images = {},
                           size_t response_in_flight_bytes = 0, size_t response_busy = 0) const {
        Totals totals;
        {
            std::lock_guard lock(totals_mu_);
            totals = totals_;
        }
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        const auto append = [&](const char* name, const char* type, const char* help, auto value) {
            out << "# HELP " << name << ' ' << help << '\n'
                << "# TYPE " << name << ' ' << type << '\n'
                << name << ' ' << value << '\n';
        };
        append("xe_serve_num_requests_running", "gauge", "Generation requests admitted to a model slot.", running_.load());
        append("xe_serve_num_requests_waiting", "gauge", "Generation requests waiting for a model slot.", waiting_.load());
        append("xe_serve_requests_failed_total", "counter", "Requests that ended with a backend error, including errors reported inside an SSE stream.",
               failed_.load(std::memory_order_relaxed));
        append("xe_serve_prompt_tokens_total", "counter", "Prompt tokens in backend-accounted requests, including cache hits.", totals.prompt);
        append("xe_serve_cached_tokens_total", "counter", "Prompt tokens reused from the prefix cache.", totals.cached);
        append("xe_serve_prefill_tokens_total", "counter", "Prompt tokens computed in prefill, excluding cache hits.", totals.prefilled);
        append("xe_serve_generation_tokens_total", "counter", "Tokens generated by the backend, including the first token.", totals.generated);
        append("xe_serve_live_generation_tokens_total", "counter", "Tokens counted during generation, including the first token and EOS. Includes tokens counted before a request fails.",
               live_generated_.load(std::memory_order_relaxed));
        append("xe_serve_decode_tokens_total", "counter", "Tokens generated after the first token of each request.", totals.decoded);
        append("xe_serve_prefill_seconds_total", "counter", "Cumulative per-request prefill duration in seconds.", totals.prefill_seconds);
        append("xe_serve_decode_seconds_total", "counter", "Cumulative per-request decode duration in seconds.", totals.decode_seconds);
        append("xe_serve_spec_drafted_tokens_total", "counter", "Draft tokens submitted for target verification.", totals.drafted);
        append("xe_serve_spec_accepted_tokens_total", "counter", "Draft tokens accepted by the target model.", totals.accepted);
        out << "# HELP xe_serve_prefix_cache_hits_total Requests that reused a prefix, by cache tier.\n"
            << "# TYPE xe_serve_prefix_cache_hits_total counter\n"
            << "xe_serve_prefix_cache_hits_total{tier=\"live\"} " << totals.live << '\n'
            << "xe_serve_prefix_cache_hits_total{tier=\"snapshot\"} " << totals.snapshot << '\n';
        append("xe_serve_prefix_cache_misses_total", "counter", "Requests with prefix caching enabled and no reusable prefix.", totals.miss);
        append("xe_serve_prefix_cache_saved_tokens_total", "counter", "Prompt tokens reused from the prefix cache.", totals.cached);
        append("xe_serve_prefix_cache_bytes", "gauge", "Bytes currently held in host prefix snapshots.", cache_bytes_ ? cache_bytes_() : 0);
        append("xe_serve_kv_pool_exhausted_total", "counter", "Unified KV-pool exhaustion events handled by the batch scheduler.",
               kv_pool_exhausted_ ? kv_pool_exhausted_() : 0);
        if (queue_wait_) queue_wait_->append_prometheus(out);
        if (cache_refusals_) {
            const Q4CaptureRefusalStats r = cache_refusals_();
            append("xe_serve_prefix_cache_capture_refused_total", "counter",
                   "Tier-2 snapshot captures declined for exceeding the host-RAM budget. Distinct from a lookup miss.",
                   r.count);
            append("xe_serve_prefix_cache_capture_refused_bytes", "gauge",
                   "Size in bytes of the largest declined snapshot. Compare against the effective budget.", r.max_bytes);
            append("xe_serve_prefix_cache_capture_refused_tokens", "gauge",
                   "Prefix length of the largest declined snapshot.", r.max_tokens);
        }
        append("xe_serve_response_history_bytes", "gauge", "Bytes accounted to stored Responses history.", history.bytes);
        append("xe_serve_response_history_entries", "gauge", "Response IDs available for continuation.", history.entries);
        append("xe_serve_response_history_hits_total", "counter", "Successful previous response lookups.", history.hits);
        append("xe_serve_response_history_misses_total", "counter", "Unavailable previous response lookups.", history.misses);
        append("xe_serve_response_history_evictions_total", "counter", "Response IDs evicted by capacity limits.", history.evictions);
        append("xe_serve_response_history_expirations_total", "counter", "Response IDs expired by age.", history.expirations);
        append("xe_serve_response_history_store_refused_total", "counter", "Responses declined for retention.", history.refused);
        append("xe_serve_response_history_too_large_total", "counter", "Stateful inputs rejected by per-request limits.", history.too_large);
        append("xe_serve_response_history_in_flight_bytes", "gauge", "Estimated bytes reserved by stateful requests.", response_in_flight_bytes);
        append("xe_serve_response_history_busy_total", "counter", "Stateful requests rejected by the in-flight budget.", response_busy);
        append("xe_serve_vision_image_cache_bytes", "gauge", "Bytes of embeddings owned by the vision cache.", images.bytes);
        append("xe_serve_vision_image_cache_entries", "gauge", "Embeddings currently owned by the vision cache.", images.entries);
        append("xe_serve_vision_image_cache_hits_total", "counter", "Vision embedding cache hits.", images.hits);
        append("xe_serve_vision_image_cache_misses_total", "counter", "Vision embedding cache misses.", images.misses);
        append("xe_serve_vision_image_cache_evictions_total", "counter", "Vision embedding capacity evictions.", images.evictions);
        return out.str();
    }
};

} // namespace xe2
