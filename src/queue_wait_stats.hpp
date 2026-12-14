// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Scheduler queue observability: how many requests wait for a slot, why the head of the queue was not
// admitted, and how long admitted requests waited. Observation only: nothing here feeds back into admission.
// Every update is a relaxed atomic add or store, so the scheduler thread pays no lock and no allocation.

#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ostream>
#include <string>
#include <string_view>

namespace xe2 {

// Why a queued request was still waiting the last time the scheduler looked at it.
//   NotBlocked  - no admission check stopped it; the wait is the time until the scheduler loop came back to
//                 the queue (a decode step, a prefill chunk or a snapshot restore ran in between).
//   NoSlot      - every serving slot was in use.
//   KvPoolAdmit - a slot was free but the unified KV pool could not yet promise the request's
//                 prompt + max_tokens next to the running jobs (KvAdmit::Wait).
enum class QueueWaitReason : int { NotBlocked = 0, NoSlot = 1, KvPoolAdmit = 2 };
inline constexpr size_t kQueueWaitReasons = 3;

inline const char* queue_wait_reason_name(QueueWaitReason r) {
    switch (r) {
        case QueueWaitReason::NotBlocked: return "not_blocked";
        case QueueWaitReason::NoSlot: return "no_slot";
        case QueueWaitReason::KvPoolAdmit: return "kv_pool_admit";
    }
    return "not_blocked";
}

// Reason the admission loop stopped with requests still queued. Mirrors the loop condition
// `while (!pending.empty() && !free_slots.empty())` followed by a `KvAdmit::Wait` break.
inline QueueWaitReason classify_admission_stop(bool slots_free, bool kv_wait) {
    if (!slots_free) return QueueWaitReason::NoSlot;
    return kv_wait ? QueueWaitReason::KvPoolAdmit : QueueWaitReason::NotBlocked;
}

class QueueWaitStats {
public:
    // Upper bounds in seconds; a request waiting longer lands in the implicit +Inf bucket.
    static constexpr std::array<double, 12> kBounds = {0.005, 0.01, 0.025, 0.05, 0.1, 0.25,
                                                       0.5,   1.0,  2.5,   5.0,  10.0, 30.0};
    // `le` label text for each bound: written as fixed strings so the scrape never shows 0.0050000000000000001.
    static constexpr std::array<const char*, 12> kBoundLabels = {"0.005", "0.01", "0.025", "0.05", "0.1", "0.25",
                                                                 "0.5",   "1",    "2.5",   "5",    "10",  "30"};

    static size_t bucket_of(double seconds) {
        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;
        for (size_t i = 0; i < kBounds.size(); ++i)
            if (seconds <= kBounds[i]) return i;
        return kBounds.size();
    }

    void set_gauges(uint64_t pending, uint64_t free_slots) {
        pending_.store(pending, std::memory_order_relaxed);
        free_slots_.store(free_slots, std::memory_order_relaxed);
    }
    void set_pending(uint64_t pending) { pending_.store(pending, std::memory_order_relaxed); }
    void set_free_slots(uint64_t free_slots) { free_slots_.store(free_slots, std::memory_order_relaxed); }
    uint64_t pending() const { return pending_.load(std::memory_order_relaxed); }
    uint64_t free_slots() const { return free_slots_.load(std::memory_order_relaxed); }

    // One scheduler iteration that ended its admission pass with requests still queued. Only a real
    // admission stop counts: NotBlocked never ends an admission pass, so it is ignored here.
    void note_blocked_iteration(QueueWaitReason r) {
        if (r == QueueWaitReason::NotBlocked) return;
        blocked_[(size_t)r].fetch_add(1, std::memory_order_relaxed);
    }
    uint64_t blocked_iterations(QueueWaitReason r) const {
        return blocked_[(size_t)r].load(std::memory_order_relaxed);
    }

    // A request left the queue after `seconds`; `r` is the last reason it was held back.
    void record_admitted(QueueWaitReason r, double seconds) {
        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;
        counts_[(size_t)r][bucket_of(seconds)].fetch_add(1, std::memory_order_relaxed);
        sum_us_[(size_t)r].fetch_add((uint64_t)std::llround(seconds * 1e6), std::memory_order_relaxed);
    }

    // A request was given a slot and its setup begins (among other work: draining deferred work, prefix restore, cache-miss
    // diagnosis, drafter and vision preparation); it ends when the request counts as running. `seconds` is the time the
    // setup took.
    void start_begin() { starting_.fetch_add(1, std::memory_order_relaxed); }
    void start_end(double seconds) {
        starting_.fetch_sub(1, std::memory_order_relaxed);
        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;
        start_us_.fetch_add((uint64_t)std::llround(seconds * 1e6), std::memory_order_relaxed);
    }
    uint64_t starting() const { return starting_.load(std::memory_order_relaxed); }
    uint64_t admitted(QueueWaitReason r) const {
        uint64_t n = 0;
        for (const auto& c : counts_[(size_t)r]) n += c.load(std::memory_order_relaxed);
        return n;
    }

    void append_prometheus(std::ostream& out) const {
        out << "# HELP xe_serve_scheduler_pending Requests in the scheduler queue, not yet given a slot.\n"
            << "# TYPE xe_serve_scheduler_pending gauge\n"
            << "xe_serve_scheduler_pending " << pending() << '\n'
            << "# HELP xe_serve_scheduler_free_slots Serving slots not occupied by a request.\n"
            << "# TYPE xe_serve_scheduler_free_slots gauge\n"
            << "xe_serve_scheduler_free_slots " << free_slots() << '\n'
            << "# HELP xe_serve_scheduler_starting Requests given a slot whose setup (among other work: draining deferred work, "
               "restoring a prefix snapshot into the slot, cache-miss diagnosis, drafter and vision preparation) has not "
               "finished; xe_serve_num_requests_waiting still counts them and xe_serve_num_requests_running does not yet. "
               "Work done before the slot is given (including the prefix-cache lookup and a Tier-3 disk read) is not counted here.\n"
            << "# TYPE xe_serve_scheduler_starting gauge\n"
            << "xe_serve_scheduler_starting " << starting() << '\n'
            << "# HELP xe_serve_scheduler_start_seconds_total Time spent between being given a slot and the end of setup "
               "(among other work: draining deferred work, snapshot restore into the slot, cache-miss diagnosis, drafter and "
               "vision preparation), summed over requests. Excludes work done before the slot is given, such as the "
               "prefix-cache lookup, which is part of xe_serve_scheduler_queue_seconds.\n"
            << "# TYPE xe_serve_scheduler_start_seconds_total counter\n";
        {
            const auto old_precision = out.precision(12);
            out << "xe_serve_scheduler_start_seconds_total " << (double)start_us_.load(std::memory_order_relaxed) / 1e6 << '\n';
            out.precision(old_precision);
        }
        out << "# HELP xe_serve_scheduler_admission_blocked_iterations_total Scheduler loop iterations that ended admission "
               "with requests still queued, by reason (no_slot, kv_pool_admit). Counts loop iterations, not requests or time.\n"
            << "# TYPE xe_serve_scheduler_admission_blocked_iterations_total counter\n";
        for (size_t r = 1; r < kQueueWaitReasons; ++r)
            out << "xe_serve_scheduler_admission_blocked_iterations_total{reason=\"" << queue_wait_reason_name((QueueWaitReason)r)
                << "\"} " << blocked_[r].load(std::memory_order_relaxed) << '\n';
        out << "# HELP xe_serve_scheduler_queue_seconds Time from entering the scheduler queue to being given a slot (it includes, "
               "among other work done before the slot is given: the image probe, live-slot matching, the KV admission check "
               "and the prefix-cache lookup, such as a Tier-3 disk read), by the last reason the request was held back "
               "(not_blocked: no admission stop happened while it was queued); a non-finite duration is recorded as 0.\n"
            << "# TYPE xe_serve_scheduler_queue_seconds histogram\n";
        for (size_t r = 0; r < kQueueWaitReasons; ++r) {
            const char* name = queue_wait_reason_name((QueueWaitReason)r);
            uint64_t cumulative = 0;
            for (size_t b = 0; b <= kBounds.size(); ++b) {
                cumulative += counts_[r][b].load(std::memory_order_relaxed);
                out << "xe_serve_scheduler_queue_seconds_bucket{reason=\"" << name << "\",le=\"";
                out << (b < kBounds.size() ? kBoundLabels[b] : "+Inf");
                out << "\"} " << cumulative << '\n';
            }
            // The caller's stream may carry max_digits10. 12 significant digits keep microsecond resolution up to
            // about 10^6 seconds of total.
            const auto old_precision = out.precision(12);
            out << "xe_serve_scheduler_queue_seconds_sum{reason=\"" << name << "\"} "
                << (double)sum_us_[r].load(std::memory_order_relaxed) / 1e6 << '\n';
            out.precision(old_precision);
            out << "xe_serve_scheduler_queue_seconds_count{reason=\"" << name << "\"} " << cumulative << '\n';
        }
    }

private:
    std::atomic<uint64_t> pending_{0}, free_slots_{0}, starting_{0}, start_us_{0};
    std::array<std::atomic<uint64_t>, kQueueWaitReasons> blocked_{};
    std::array<std::array<std::atomic<uint64_t>, kBounds.size() + 1>, kQueueWaitReasons> counts_{};
    std::array<std::atomic<uint64_t>, kQueueWaitReasons> sum_us_{};
};

// A request can reach a terminal path twice (a cleanup step throws after its line was written and the batch
// fail-closed handler then closes the same job). take() is true exactly once per request.
class LogOnce {
public:
    bool take() { return !taken_.exchange(true, std::memory_order_relaxed); }
private:
    std::atomic<bool> taken_{false};
};

// Fields of the opt-in per-request log line (--log-requests).
struct RequestLogFields {
    uint64_t id = 0;               // scheduler sequence number, not a client-visible id
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int recomputed_tokens = 0;     // prompt tokens prefilled for this request (prompt - cached when it ran to the end)
    std::string_view tier;         // live | snapshot | miss | off (cache disabled) | none (no lookup result was applied to
                                   // a slot: cancelled or refused while queued, vision probe or setup failed first)
    std::string_view miss_reason;  // cache-miss inspector reason; empty when none
    int max_tokens = 0;            // effective cap after the HTTP default and the KV-pool clamp
    bool max_tokens_defaulted = false; // the client sent no max_tokens / max_completion_tokens
    double queue_ms = 0;
    // Last reason the request was held back while queued (not the only one it may have met).
    QueueWaitReason wait_reason = QueueWaitReason::NotBlocked;
    std::string_view outcome = "ok";  // ok | cancelled | error | rejected
    // The engine finish reason (stop | length), also for a cancelled request that ran; none when there are no final stats.
    std::string_view finish = "none";
};

// One line, space-separated key=value, no free text: every value is a number or a fixed token.
inline std::string format_request_log(const RequestLogFields& f) {
    char ms[32];
    std::snprintf(ms, sizeof(ms), "%.1f", std::isfinite(f.queue_ms) && f.queue_ms > 0 ? f.queue_ms : 0.0);
    std::string s = "[req] id=j" + std::to_string(f.id);
    s += " prompt_tokens=" + std::to_string(f.prompt_tokens);
    s += " cached_tokens=" + std::to_string(f.cached_tokens);
    s += " recomputed_tokens=" + std::to_string(f.recomputed_tokens);
    s += " tier=" + std::string(f.tier.empty() ? std::string_view("off") : f.tier);
    s += " miss_reason=" + std::string(f.miss_reason.empty() ? std::string_view("-") : f.miss_reason);
    s += " max_tokens=" + std::to_string(f.max_tokens);
    s += std::string(" max_tokens_default=") + (f.max_tokens_defaulted ? "1" : "0");
    s += std::string(" queue_ms=") + ms;
    s += std::string(" wait_reason=") + queue_wait_reason_name(f.wait_reason);
    s += " outcome=" + std::string(f.outcome);
    s += " finish=" + std::string(f.finish.empty() ? std::string_view("none") : f.finish);
    return s;
}

} // namespace xe2
