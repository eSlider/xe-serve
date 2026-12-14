// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"
#include "proto_common.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <list>
#include <iterator>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace xe2::responses {

struct HistoryLimits {
    size_t bytes = 512ULL << 20;
    size_t responses = 128;
    size_t expanded_bytes = 128ULL << 20;
    std::chrono::seconds ttl{3600};
    size_t in_flight_bytes = 1024ULL << 20;

    bool enabled() const {
        return bytes && responses && expanded_bytes && in_flight_bytes;
    }
};

// Charges an estimate for a stateful request through preparation, queueing and
// generation, including the snapshot it pins even if its ID is evicted.
class HistoryAdmission {
public:
    explicit HistoryAdmission(size_t capacity) : capacity_(capacity) {}

    class Lease {
    public:
        Lease(HistoryAdmission& admission, size_t bytes) {
            if (bytes > admission.capacity_) return;
            size_t used = admission.used_.load(std::memory_order_relaxed);
            do {
                if (used > admission.capacity_ - bytes) {
                    admission.rejected_.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            } while (!admission.used_.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed));
            admission_ = &admission;
            bytes_ = bytes;
        }

        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;

        ~Lease() {
            if (admission_) admission_->used_.fetch_sub(bytes_, std::memory_order_relaxed);
        }

        explicit operator bool() const { return admission_ != nullptr; }

    private:
        HistoryAdmission* admission_ = nullptr;
        size_t bytes_ = 0;
    };

    size_t used_bytes() const { return used_.load(std::memory_order_relaxed); }
    size_t rejected() const { return rejected_.load(std::memory_order_relaxed); }

private:
    const size_t capacity_;
    std::atomic<size_t> used_{0};
    std::atomic<size_t> rejected_{0};
};

// Flat snapshots share immutable items. Ancestors stay alive while referenced by
// another stored response or by an in-flight reader after eviction.
class ResponseHistory {
    struct Segment {
        Segment(std::vector<JsonVal>&& value, size_t size) : items(std::move(value)), bytes(size) {}

        const std::vector<JsonVal> items;
        const size_t bytes;
        size_t stored_refs = 0; // Guarded by mutex_.
    };

    struct Snapshot {
        std::vector<std::shared_ptr<Segment>> segments;
        size_t item_bytes = 0;

        size_t overhead() const {
            return sizeof(Snapshot) + segments.capacity() * sizeof(segments[0]);
        }
    };

public:
    using Clock = std::chrono::steady_clock;

    struct Stats {
        size_t bytes = 0, entries = 0;
        size_t hits = 0, misses = 0, evictions = 0, expirations = 0;
        size_t refused = 0, too_large = 0;
    };

    struct Request {
        std::string previous_id;
        bool store = false;
        size_t workspace_bytes = 0;
        std::shared_ptr<const Snapshot> previous;
        std::vector<JsonVal> items;

        // Views remain valid until this request releases its snapshot and items.
        std::vector<std::span<const JsonVal>> input_segments() const {
            if (!previous && !store) return {};
            std::vector<std::span<const JsonVal>> spans;
            spans.reserve(previous ? previous->segments.size() + 1 : 1);
            if (previous) {
                for (const auto& segment : previous->segments) spans.emplace_back(segment->items);
            }
            spans.emplace_back(items);
            return spans;
        }
    };

    enum class Error { None, InvalidInput, UnknownResponse, TooLarge };

    explicit ResponseHistory(HistoryLimits limits = {}) : limits_(limits) {}

    Error resolve(JsonVal& body, Request& request, Clock::time_point now = Clock::now()) {
        if (const auto* store = proto::jget(body, "store"); store && store->type != JsonVal::Null) {
            if (store->type != JsonVal::Bool) return Error::InvalidInput;
            request.store = store->b && limits_.enabled();
            if (store->b && !request.store) {
                std::lock_guard lock(mutex_);
                ++stats_.refused;
            }
        }
        if (const auto* prev = proto::jget(body, "previous_response_id"); prev && prev->type != JsonVal::Null) {
            if (prev->type != JsonVal::String || prev->str.empty()) return Error::InvalidInput;
            request.previous_id = prev->str;
            request.previous = lookup(request.previous_id, now);
            if (!request.previous) return Error::UnknownResponse;
        }
        if (!request.previous && !request.store) return Error::None;

        auto input = body.obj.find("input");
        if (input == body.obj.end()) return Error::InvalidInput;
        if (input->second.type == JsonVal::String) {
            auto message = proto::jv_obj();
            message.obj["role"] = proto::jv_str("user");
            message.obj["content"] = std::move(input->second);
            request.items.push_back(std::move(message));
        } else if (input->second.type == JsonVal::Array) {
            request.items = std::move(input->second.arr);
        } else {
            return Error::InvalidInput;
        }
        body.obj.erase(input);
        body.obj.erase("previous_response_id");

        const size_t prior_bytes = request.previous ? request.previous->item_bytes : 0;
        const size_t input_bytes = vector_bytes(request.items);
        // Charge the borrowed input and headroom for chat JSON, rendered messages,
        // and image decoding. This is workspace accounting, not an RSS bound.
        const size_t limit = limits_.in_flight_bytes / workspace_factor;
        const size_t other_bytes = allocations(body);
        if (prior_bytes > limits_.expanded_bytes || input_bytes > limits_.expanded_bytes - prior_bytes ||
            prior_bytes > limit || input_bytes > limit - prior_bytes || other_bytes > limit - prior_bytes - input_bytes) {
            std::lock_guard lock(mutex_);
            ++stats_.too_large;
            return Error::TooLarge;
        }
        request.workspace_bytes = workspace_factor * (prior_bytes + input_bytes + other_bytes);
        return Error::None;
    }

    bool remember(std::string id, Request&& request, const std::vector<std::string>& output,
                  Clock::time_point now = Clock::now()) {
        if (!request.store) return false;
        const size_t prior_bytes = request.previous ? request.previous->item_bytes : 0;
        for (const auto& item : output) request.items.push_back(JsonParser::parse(item));
        const size_t segment_bytes = sizeof(Segment) + vector_bytes(request.items);
        const size_t usable_bytes = std::min(limits_.expanded_bytes, limits_.in_flight_bytes / workspace_factor);
        if (prior_bytes > usable_bytes || segment_bytes > usable_bytes - prior_bytes) {
            std::lock_guard lock(mutex_);
            ++stats_.refused;
            return false;
        }
        auto snapshot = std::make_shared<Snapshot>();
        if (request.previous) snapshot->segments = request.previous->segments;
        snapshot->item_bytes = prior_bytes + segment_bytes;
        snapshot->segments.push_back(std::make_shared<Segment>(std::move(request.items), segment_bytes));
        const size_t overhead = snapshot->overhead() + id.capacity() + 1
            + sizeof(Entries::value_type) + 2 * sizeof(void*);
        if (snapshot->item_bytes > limits_.bytes || overhead > limits_.bytes - snapshot->item_bytes) {
            std::lock_guard lock(mutex_);
            ++stats_.refused;
            return false;
        }

        Entries retired;
        {
            std::lock_guard lock(mutex_);
            expire_locked(now, retired);
            entries_.emplace_front(std::move(id), std::move(snapshot), overhead, now);
            const auto& entry = entries_.front();
            stats_.bytes += entry.overhead;
            for (const auto& segment : entry.snapshot->segments) {
                if (segment->stored_refs++ == 0) stats_.bytes += segment->bytes;
            }
            while (entries_.size() > limits_.responses || stats_.bytes > limits_.bytes) {
                retire_locked(std::prev(entries_.end()), retired);
                ++stats_.evictions;
            }
        }
        return true;
    }

    Stats stats(Clock::time_point now = Clock::now()) {
        Entries retired;
        std::lock_guard lock(mutex_);
        expire_locked(now, retired);
        Stats out = stats_;
        out.entries = entries_.size();
        return out;
    }

private:
    static constexpr size_t workspace_factor = 4;

    struct Entry {
        std::string id;
        std::shared_ptr<const Snapshot> snapshot;
        size_t overhead;
        Clock::time_point stored_at;
    };
    using Entries = std::list<Entry>;

    // Each child object is accounted for by its enclosing array or map node.
    // Charge map links and string allocation conservatively, including short strings.
    static size_t allocations(const JsonVal& item) {
        size_t bytes = item.str.capacity() + 1 + vector_bytes(item.arr);
        // The recorded key order (tool-call arguments parsed with JsonParser::Order::Arguments) is heap too.
        bytes += item.key_order.capacity() * sizeof(std::string);
        for (const auto& key : item.key_order) bytes += key.capacity() + 1;
        for (const auto& [key, child] : item.obj) {
            bytes += sizeof(std::pair<const std::string, JsonVal>)
                + 4 * sizeof(void*) + key.capacity() + 1 + allocations(child);
        }
        return bytes;
    }

    static size_t vector_bytes(const std::vector<JsonVal>& items) {
        size_t bytes = items.capacity() * sizeof(JsonVal);
        for (const auto& item : items) bytes += allocations(item);
        return bytes;
    }

    void retire_locked(Entries::iterator it, Entries& retired) {
        stats_.bytes -= it->overhead;
        for (const auto& segment : it->snapshot->segments) {
            if (--segment->stored_refs == 0) stats_.bytes -= segment->bytes;
        }
        retired.splice(retired.end(), entries_, it);
    }

    void expire_locked(Clock::time_point now, Entries& retired) {
        if (limits_.ttl.count() == 0) return;
        for (auto it = entries_.begin(); it != entries_.end();) {
            auto entry = it++;
            if (now - entry->stored_at < limits_.ttl) continue;
            retire_locked(entry, retired);
            ++stats_.expirations;
        }
    }

    std::shared_ptr<const Snapshot> lookup(const std::string& id, Clock::time_point now) {
        Entries retired;
        std::lock_guard lock(mutex_);
        expire_locked(now, retired);
        const auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& entry) {
            return entry.id == id;
        });
        if (it == entries_.end()) {
            ++stats_.misses;
            return {};
        }
        ++stats_.hits;
        entries_.splice(entries_.begin(), entries_, it);
        return entries_.front().snapshot;
    }

    const HistoryLimits limits_;
    Stats stats_;
    std::mutex mutex_;
    Entries entries_;
};

} // namespace xe2::responses
