// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/queue_wait_stats.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <sstream>
#include <thread>
#include <vector>

using namespace xe2;

static bool has(const std::string& text, const std::string& needle) { return text.find(needle) != std::string::npos; }

// Minimal text-exposition validator: every non-empty line is "# HELP name text", "# TYPE name type" or "name[{labels}] value";
// each family has exactly one HELP and one TYPE and both come before its first sample; no stray lines.
static std::string exposition_error(const std::string& text) {
    std::set<std::string> help, type, sampled;
    std::istringstream in(text);
    std::string line;
    auto family = [&](std::string n) {
        for (const char* suf : {"_bucket", "_sum", "_count"}) {
            const std::string s(suf);
            if (n.size() > s.size() && n.compare(n.size() - s.size(), s.size(), s) == 0 && type.count(n.substr(0, n.size() - s.size())))
                return n.substr(0, n.size() - s.size());
        }
        return n;
    };
    while (std::getline(in, line)) {
        if (line.empty()) return "empty line";
        if (line.rfind("# HELP ", 0) == 0 || line.rfind("# TYPE ", 0) == 0) {
            const bool is_help = line[2] == 'H';
            const size_t sp = line.find(' ', 7);
            if (sp == std::string::npos || line.find_first_not_of(' ', sp + 1) == std::string::npos)
                return "metadata line without text: " + line;
            const std::string name = line.substr(7, sp - 7);
            if (sampled.count(name)) return "metadata after samples: " + name;
            if (!(is_help ? help : type).insert(name).second) return std::string(is_help ? "duplicate HELP " : "duplicate TYPE ") + name;
            continue;
        }
        if (line[0] == '#') return "stray comment: " + line;
        const size_t end = line.find_first_of("{ ");
        if (end == std::string::npos || end == 0) return "malformed sample: " + line;
        const std::string fam = family(line.substr(0, end));
        if (!help.count(fam) || !type.count(fam)) return "sample before its HELP/TYPE: " + line;
        if (line.find(' ', line[end] == '{' ? line.find('}') : end) == std::string::npos) return "sample without value: " + line;
        sampled.insert(fam);
    }
    for (const auto& n : help) if (!type.count(n)) return "HELP without TYPE: " + n;
    for (const auto& n : type) if (!help.count(n)) return "TYPE without HELP: " + n;
    return "";
}

int main() {
    // Reason classification follows the admission loop: no slot beats everything, a KV wait needs a free slot.
    assert(classify_admission_stop(false, false) == QueueWaitReason::NoSlot);
    assert(classify_admission_stop(false, true) == QueueWaitReason::NoSlot);
    assert(classify_admission_stop(true, true) == QueueWaitReason::KvPoolAdmit);
    assert(classify_admission_stop(true, false) == QueueWaitReason::NotBlocked);
    assert(std::string(queue_wait_reason_name(QueueWaitReason::NoSlot)) == "no_slot");
    assert(std::string(queue_wait_reason_name(QueueWaitReason::KvPoolAdmit)) == "kv_pool_admit");
    assert(std::string(queue_wait_reason_name(QueueWaitReason::NotBlocked)) == "not_blocked");

    // Bucket edges are inclusive upper bounds; garbage lands in the first bucket, overflow in +Inf.
    assert(QueueWaitStats::bucket_of(0.0) == 0);
    assert(QueueWaitStats::bucket_of(0.005) == 0);
    assert(QueueWaitStats::bucket_of(0.0051) == 1);
    assert(QueueWaitStats::bucket_of(30.0) == QueueWaitStats::kBounds.size() - 1);
    assert(QueueWaitStats::bucket_of(30.1) == QueueWaitStats::kBounds.size());
    assert(QueueWaitStats::bucket_of(-1.0) == 0);
    assert(QueueWaitStats::bucket_of(std::numeric_limits<double>::quiet_NaN()) == 0);

    QueueWaitStats st;
    st.set_gauges(7, 3);
    st.note_blocked_iteration(QueueWaitReason::NoSlot);
    st.note_blocked_iteration(QueueWaitReason::NoSlot);
    st.note_blocked_iteration(QueueWaitReason::KvPoolAdmit);
    st.note_blocked_iteration(QueueWaitReason::NotBlocked); // never ends an admission pass: ignored
    assert(st.blocked_iterations(QueueWaitReason::NotBlocked) == 0);
    st.record_admitted(QueueWaitReason::KvPoolAdmit, 0.4);  // le=0.5
    st.record_admitted(QueueWaitReason::KvPoolAdmit, 60.0); // +Inf
    st.record_admitted(QueueWaitReason::NotBlocked, 0.001);
    assert(st.pending() == 7 && st.free_slots() == 3);
    assert(st.blocked_iterations(QueueWaitReason::NoSlot) == 2);
    assert(st.admitted(QueueWaitReason::KvPoolAdmit) == 2);
    assert(st.admitted(QueueWaitReason::NoSlot) == 0);

    st.start_begin();
    st.start_begin();
    st.start_end(0.25);
    assert(st.starting() == 1);
    st.record_admitted(QueueWaitReason::NotBlocked, 0.0000007); // rounds to 1 us, not truncated to 0

    // The scrape stream runs at max_digits10 in production: bounds and sums must still print as short decimals,
    // and the caller's precision must be left as it was.
    std::ostringstream o;
    o.precision(17);
    st.append_prometheus(o);
    assert(o.precision() == 17);
    const std::string text = o.str();
    assert(exposition_error(text).empty());
    assert(has(text, "xe_serve_scheduler_starting 1\n"));
    assert(has(text, "xe_serve_scheduler_start_seconds_total 0.25\n"));
    assert(has(text, "xe_serve_scheduler_queue_seconds_sum{reason=\"not_blocked\"} 0.001001\n"));
    assert(has(text, "xe_serve_scheduler_pending 7\n"));
    assert(has(text, "xe_serve_scheduler_free_slots 3\n"));
    assert(has(text, "xe_serve_scheduler_admission_blocked_iterations_total{reason=\"no_slot\"} 2\n"));
    assert(has(text, "xe_serve_scheduler_admission_blocked_iterations_total{reason=\"kv_pool_admit\"} 1\n"));
    // not_blocked is a histogram label only; the blocked counter has just the two real admission stops.
    assert(!has(text, "xe_serve_scheduler_admission_blocked_iterations_total{reason=\"not_blocked\"}"));
    assert(has(text, "xe_serve_scheduler_queue_seconds_bucket{reason=\"kv_pool_admit\",le=\"0.005\"} 0\n"));
    // Histogram buckets are cumulative and +Inf equals _count.
    assert(has(text, "xe_serve_scheduler_queue_seconds_bucket{reason=\"kv_pool_admit\",le=\"0.25\"} 0\n"));
    assert(has(text, "xe_serve_scheduler_queue_seconds_bucket{reason=\"kv_pool_admit\",le=\"0.5\"} 1\n"));
    assert(has(text, "xe_serve_scheduler_queue_seconds_bucket{reason=\"kv_pool_admit\",le=\"30\"} 1\n"));
    assert(has(text, "xe_serve_scheduler_queue_seconds_bucket{reason=\"kv_pool_admit\",le=\"+Inf\"} 2\n"));
    assert(has(text, "xe_serve_scheduler_queue_seconds_count{reason=\"kv_pool_admit\"} 2\n"));
    assert(has(text, "xe_serve_scheduler_queue_seconds_sum{reason=\"kv_pool_admit\"} 60.4\n"));
    assert(has(text, "xe_serve_scheduler_queue_seconds_count{reason=\"no_slot\"} 0\n"));
    assert(has(text, "xe_serve_scheduler_queue_seconds_bucket{reason=\"not_blocked\",le=\"0.005\"} 2\n"));
    // HELP/TYPE appear once per metric family.
    assert(text.find("# TYPE xe_serve_scheduler_queue_seconds histogram") == text.rfind("# TYPE xe_serve_scheduler_queue_seconds histogram"));

    // Concurrent recorders must not lose counts (the scheduler thread is the only writer in production, so this guards the type, not a known race).
    QueueWaitStats shared;
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; ++t)
        ts.emplace_back([&] {
            for (int i = 0; i < 50000; ++i) shared.record_admitted(QueueWaitReason::NoSlot, 0.02);
        });
    for (auto& t : ts) t.join();
    assert(shared.admitted(QueueWaitReason::NoSlot) == 400000);

    {   // every negative duration, however small or large, records as zero (the sum is unsigned microseconds)
        const double negs[] = {-6e-7, -1e-6, -1e-3, -0.01, -0.1, -0.2, -0.25, -0.5, -0.99, -1.0, -2.0, -1e3};
        for (double v : negs) {
            QueueWaitStats n;
            n.record_admitted(QueueWaitReason::NoSlot, v);
            n.start_begin();
            n.start_end(v);
            std::ostringstream no;
            n.append_prometheus(no);
            assert(has(no.str(), "xe_serve_scheduler_queue_seconds_sum{reason=\"no_slot\"} 0\n"));
            assert(has(no.str(), "xe_serve_scheduler_start_seconds_total 0\n"));
            assert(has(no.str(), "xe_serve_scheduler_queue_seconds_bucket{reason=\"no_slot\",le=\"0.005\"} 1\n"));
        }
    }
    {   // a large total needs more than 12 significant digits to show the microseconds: 12 digits must cut it
        QueueWaitStats big;
        big.start_begin();
        big.start_end(1234567.891234);
        big.record_admitted(QueueWaitReason::NoSlot, 1234567.891234);
        std::ostringstream bo;
        bo.precision(17);
        big.append_prometheus(bo);
        assert(has(bo.str(), "xe_serve_scheduler_start_seconds_total 1234567.89123\n"));
        assert(has(bo.str(), "xe_serve_scheduler_queue_seconds_sum{reason=\"no_slot\"} 1234567.89123\n"));
        // The HELP prose is documentation: check it is present and non-empty, not pinned verbatim.
        assert(exposition_error(bo.str()).empty());
    }
    {   // the summed seconds must not lose updates either: 400000 * 0.02 s = 8000 s
        std::ostringstream so;
        shared.append_prometheus(so);
        assert(has(so.str(), "xe_serve_scheduler_queue_seconds_sum{reason=\"no_slot\"} 8000\n"));
    }
    {   // rounding to the nearest microsecond (neither truncated nor ceiled)
        QueueWaitStats u;
        u.start_begin();
        u.start_end(0.0000012);                       // 1.2 us rounds down to 1 us (ceil would give 2)
        u.record_admitted(QueueWaitReason::NoSlot, 0.0000012);
        std::ostringstream uo;
        uo.precision(17);
        u.append_prometheus(uo);
        assert(has(uo.str(), "xe_serve_scheduler_start_seconds_total 1e-06\n"));
        assert(has(uo.str(), "xe_serve_scheduler_queue_seconds_sum{reason=\"no_slot\"} 1e-06\n"));
    }
    {   // rounding to microseconds and 12 significant digits, through a stream that carries max_digits10
        QueueWaitStats q;
        q.start_begin();
        q.start_end(0.0000007);                       // 1 us, not truncated to 0
        q.record_admitted(QueueWaitReason::NoSlot, 0.0000007);
        std::ostringstream qo;
        qo.precision(17);
        q.append_prometheus(qo);
        assert(has(qo.str(), "xe_serve_scheduler_start_seconds_total 1e-06\n"));
        assert(has(qo.str(), "xe_serve_scheduler_queue_seconds_sum{reason=\"no_slot\"} 1e-06\n"));
        QueueWaitStats q2;
        q2.start_begin();
        q2.start_end(0.000085);                       // 16 digits would print 8.500000000000001e-05
        q2.record_admitted(QueueWaitReason::NoSlot, 0.000085);
        std::ostringstream qo2;
        qo2.precision(17);
        q2.append_prometheus(qo2);
        assert(has(qo2.str(), "xe_serve_scheduler_start_seconds_total 8.5e-05\n"));
        assert(has(qo2.str(), "xe_serve_scheduler_queue_seconds_sum{reason=\"no_slot\"} 8.5e-05\n"));
    }

    // Request log line: stable key order, defaults for empty tier / miss reason, no negative or NaN time.
    RequestLogFields f;
    f.id = 12;
    f.prompt_tokens = 900;
    f.cached_tokens = 512;
    f.recomputed_tokens = 388;
    f.tier = "snapshot";
    f.max_tokens = 262000;
    f.max_tokens_defaulted = true;
    f.queue_ms = 1234.56;
    f.wait_reason = QueueWaitReason::KvPoolAdmit;
    {   // the first decimal must come from rounding, not from adding a constant: 12.34 -> 12.3, 12.36 -> 12.4
        RequestLogFields d = f;
        d.queue_ms = 12.34;
        assert(has(format_request_log(d), "queue_ms=12.3 "));
        d.queue_ms = 12.36;
        assert(has(format_request_log(d), "queue_ms=12.4 "));
        d.queue_ms = 123456.7;                        // six integer digits must not be cut by the buffer
        assert(has(format_request_log(d), "queue_ms=123456.7 "));
        d.queue_ms = 1234567.8;                       // seven integer digits (about 20 minutes)
        assert(has(format_request_log(d), "queue_ms=1234567.8 "));
        d.queue_ms = 12345678901.2;                   // far larger than any real wait; still printed whole
        assert(has(format_request_log(d), "queue_ms=12345678901.2 "));
        d.queue_ms = 0.049;
        assert(has(format_request_log(d), "queue_ms=0.0 "));
        d.queue_ms = 0.051;
        assert(has(format_request_log(d), "queue_ms=0.1 "));
        d.queue_ms = 99999.94;                        // just below a rounding boundary: scaling by 1.00001 would flip it
        assert(has(format_request_log(d), "queue_ms=99999.9 "));
    }
    assert(format_request_log(f) ==
           "[req] id=j12 prompt_tokens=900 cached_tokens=512 recomputed_tokens=388 tier=snapshot miss_reason=- "
           "max_tokens=262000 max_tokens_default=1 queue_ms=1234.6 wait_reason=kv_pool_admit outcome=ok finish=none");
    RequestLogFields g;
    g.tier = "miss";
    g.miss_reason = "token_mismatch";
    g.queue_ms = std::numeric_limits<double>::quiet_NaN();
    const std::string line = format_request_log(g);
    assert(has(line, "tier=miss miss_reason=token_mismatch max_tokens=0 max_tokens_default=0 queue_ms=0.0 wait_reason=not_blocked outcome=ok finish=none"));
    assert(has(format_request_log(RequestLogFields{}), "tier=off miss_reason=-"));
    RequestLogFields none;
    none.tier = "none";
    assert(has(format_request_log(none), "tier=none miss_reason=-"));
    RequestLogFields h;
    h.outcome = "rejected";
    h.finish = "length";
    assert(has(format_request_log(h), "outcome=rejected finish=length"));
    RequestLogFields no_finish;
    no_finish.finish = ""; // cancelled before decode populated the engine finish reason
    assert(has(format_request_log(no_finish), "outcome=ok finish=none"));
    assert(line.find('\n') == std::string::npos);

    // The validator itself rejects the malformed shapes the checks below rely on.
    assert(!exposition_error("# TYPE a gauge\na 1\n# HELP a x\n").empty());   // HELP after the sample
    assert(!exposition_error("# HELP a x\n# HELP a y\n# TYPE a gauge\na 1\n").empty());   // duplicate HELP
    assert(!exposition_error("# HELP a x\ny\n# TYPE a gauge\na 1\n").empty());   // line break inside HELP
    assert(!exposition_error("# HELP a \n# TYPE a gauge\na 1\n").empty());       // empty HELP text
    assert(exposition_error("# HELP a x\n# TYPE a gauge\na 1\n").empty());

    // The two gauges are independent stores.
    {
        QueueWaitStats g;
        g.set_pending(5); g.set_free_slots(9);
        assert(g.pending() == 5 && g.free_slots() == 9);
        g.set_pending(6);
        assert(g.pending() == 6 && g.free_slots() == 9);
        g.set_free_slots(2);
        assert(g.pending() == 6 && g.free_slots() == 2);
        g.set_gauges(1, 3);
        assert(g.pending() == 1 && g.free_slots() == 3);
    }

    // Garbage durations (NaN, infinity, negative) count as zero-length waits and never reach the text output.
    {
        QueueWaitStats g;
        assert(QueueWaitStats::bucket_of(std::numeric_limits<double>::infinity()) == 0);
        g.record_admitted(QueueWaitReason::NoSlot, -0.5);
        g.record_admitted(QueueWaitReason::NoSlot, -0.3);
        g.record_admitted(QueueWaitReason::NoSlot, -1e-9);
        g.record_admitted(QueueWaitReason::NoSlot, std::numeric_limits<double>::quiet_NaN());
        g.record_admitted(QueueWaitReason::NoSlot, -3.0);
        g.record_admitted(QueueWaitReason::NoSlot, std::numeric_limits<double>::infinity());
        for (int i = 0; i < 5; ++i) g.start_begin();
        g.start_end(std::numeric_limits<double>::quiet_NaN());
        g.start_end(-1.0);
        g.start_end(-0.3);
        g.start_end(-1e-9);
        g.start_end(std::numeric_limits<double>::infinity());
        assert(g.starting() == 0);
        std::ostringstream go;
        g.append_prometheus(go);
        const std::string gt = go.str();
        assert(has(gt, "xe_serve_scheduler_queue_seconds_bucket{reason=\"no_slot\",le=\"0.005\"} 6\n"));
        assert(has(gt, "xe_serve_scheduler_queue_seconds_sum{reason=\"no_slot\"} 0\n"));
        assert(has(gt, "xe_serve_scheduler_start_seconds_total 0\n"));
        assert(!has(gt, "nan") && !has(gt, " inf") && !has(gt, "} -") && !has(gt, "total -") && exposition_error(gt).empty());
    }

    // Every bucket label, and sums with more than 6 significant digits, under a 17-digit stream.
    {
        QueueWaitStats g;
        g.record_admitted(QueueWaitReason::KvPoolAdmit, 123456.789012);
        g.start_begin();
        g.start_end(123456.789012);
        std::ostringstream go;
        go.precision(17);
        g.append_prometheus(go);
        const std::string gt = go.str();
        const char* labels[] = {"0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30", "+Inf"};
        for (const char* l : labels)
            assert(has(gt, std::string("xe_serve_scheduler_queue_seconds_bucket{reason=\"kv_pool_admit\",le=\"") + l + "\"}"));
        assert(has(gt, "xe_serve_scheduler_queue_seconds_sum{reason=\"kv_pool_admit\"} 123456.789012\n"));
        assert(has(gt, "xe_serve_scheduler_start_seconds_total 123456.789012\n"));
    }

    // bucket_of agrees with kBounds at every limit and just above it, and each printed label is the same number as its bound.
    for (size_t i = 0; i < QueueWaitStats::kBounds.size(); ++i) {
        const double b = QueueWaitStats::kBounds[i];
        assert(QueueWaitStats::bucket_of(b) == i);
        assert(QueueWaitStats::bucket_of(std::nextafter(b, 1e9)) == i + 1);
        assert(std::stod(QueueWaitStats::kBoundLabels[i]) == b);
    }

    // The six families: exact # TYPE line and a # HELP line for each.
    {
        QueueWaitStats g;
        std::ostringstream go;
        g.append_prometheus(go);
        const std::string gt = go.str();
        const char* types[][2] = {{"xe_serve_scheduler_pending", "gauge"}, {"xe_serve_scheduler_free_slots", "gauge"},
                                  {"xe_serve_scheduler_starting", "gauge"}, {"xe_serve_scheduler_start_seconds_total", "counter"},
                                  {"xe_serve_scheduler_admission_blocked_iterations_total", "counter"}, {"xe_serve_scheduler_queue_seconds", "histogram"}};
        for (const auto& ty : types) {
            assert(has(gt, std::string("# TYPE ") + ty[0] + " " + ty[1] + "\n"));
            assert(has(gt, std::string("# HELP ") + ty[0] + " "));
        }
    }

    // A negative queue time prints as 0.0, never as a negative number.
    {
        RequestLogFields neg;
        neg.queue_ms = -5.0;
        assert(has(format_request_log(neg), "queue_ms=0.0 "));
        neg.queue_ms = -0.5;
        assert(has(format_request_log(neg), "queue_ms=0.0 "));
        neg.queue_ms = -0.3;
        assert(has(format_request_log(neg), "queue_ms=0.0 "));
        neg.queue_ms = -1e-9;
        assert(has(format_request_log(neg), "queue_ms=0.0 "));
        neg.queue_ms = std::numeric_limits<double>::infinity();
        assert(has(format_request_log(neg), "queue_ms=0.0 "));
        neg.queue_ms = -0.0;
        assert(has(format_request_log(neg), "queue_ms=0.0 "));
    }

    // One line per request even when a request crosses two terminal paths.
    LogOnce once;
    assert(once.take());
    assert(!once.take());
    assert(!once.take());
    LogOnce other;
    assert(other.take());
    // Under contention exactly one caller wins each guard (threads are released together and walk the guards in lock step).
    {
        constexpr int kGuards = 20000;
        std::vector<LogOnce> guards(kGuards);
        std::vector<std::atomic<int>> wins(kGuards);
        std::atomic<bool> go{false};
        std::vector<std::thread> ws;
        for (int t = 0; t < 8; ++t)
            ws.emplace_back([&] {
                while (!go.load(std::memory_order_acquire)) {}
                for (int i = 0; i < kGuards; ++i) if (guards[(size_t)i].take()) wins[(size_t)i].fetch_add(1);
            });
        go.store(true, std::memory_order_release);
        for (auto& w : ws) w.join();
        for (int i = 0; i < kGuards; ++i) assert(wins[(size_t)i].load() == 1);
    }

    std::puts("test_queue_wait_stats: OK");
    return 0;
}
