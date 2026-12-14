// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace xe2 {

// Persistent CPU worker pool for parallel multi-slot speculative propose_finish().
// Each run() publishes an immutable generation-owned Job (shared_ptr), so delayed
// workers from an earlier generation can never race with a subsequent run()'s
// counters or task closure. Worker exceptions are captured and rethrown on the caller.
class ProposeFinishPool {
public:
    explicit ProposeFinishPool(int num_workers = 0) {
        int nw = num_workers;
        if (nw <= 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            nw = std::clamp(hw > 1 ? static_cast<int>(hw) - 1 : 1, 1, 7);
        }
        workers_.reserve(static_cast<size_t>(nw));
        for (int w = 0; w < nw; ++w) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    ProposeFinishPool(const ProposeFinishPool&) = delete;
    ProposeFinishPool& operator=(const ProposeFinishPool&) = delete;

    ~ProposeFinishPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            current_job_.reset();
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int num_workers() const noexcept { return static_cast<int>(workers_.size()); }

    void run(int n, std::function<void(int)> fn) {
        if (n <= 0) return;
        if (n == 1) {
            fn(0);
            return;
        }
        auto job = std::make_shared<Job>(std::move(fn), n);
        {
            std::lock_guard<std::mutex> lk(mu_);
            current_job_ = job;
            ++gen_;
        }
        cv_work_.notify_all();

        // Caller participates immediately to avoid wake latency on slot 0.
        execute_job(*job);

        if (job->done_items.load(std::memory_order_acquire) < n) {
            std::unique_lock<std::mutex> lk(job->done_mu);
            job->cv_done.wait(lk, [&] {
                return job->done_items.load(std::memory_order_acquire) >= n;
            });
        }

        // Release pool's reference to the completed job (any still-exiting worker keeps its own shared_ptr).
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (current_job_.get() == job.get()) current_job_.reset();
        }

        std::exception_ptr err;
        {
            std::lock_guard<std::mutex> lk(job->err_mu);
            err = job->first_error;
        }
        if (err) std::rethrow_exception(err);
    }

private:
    struct Job {
        std::function<void(int)> fn;
        const int total_items;
        std::atomic<int> next_item{0};
        std::atomic<int> done_items{0};
        std::mutex done_mu;
        std::condition_variable cv_done;
        std::mutex err_mu;
        std::exception_ptr first_error;

        Job(std::function<void(int)> f, int n) : fn(std::move(f)), total_items(n) {}
    };

    static void execute_job(Job& job) noexcept {
        const int n = job.total_items;
        while (true) {
            const int idx = job.next_item.fetch_add(1, std::memory_order_acq_rel);
            if (idx >= n) break;
            try {
                job.fn(idx);
            } catch (...) {
                std::lock_guard<std::mutex> lk(job.err_mu);
                if (!job.first_error) job.first_error = std::current_exception();
            }
            if (job.done_items.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
                std::lock_guard<std::mutex> lk(job.done_mu);
                job.cv_done.notify_one();
            }
        }
    }

    void worker_loop() {
        uint64_t my_gen = 0;
        while (true) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&] { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                job = current_job_;
            }
            if (job) execute_job(*job);
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::shared_ptr<Job> current_job_;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

} // namespace xe2
