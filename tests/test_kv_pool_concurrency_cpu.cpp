// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unified KV-pool concurrency test. Level Zero is fault-injected below;
// no GPU or driver is required.
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
constexpr ze_result_t ok = ZE_RESULT_SUCCESS;
std::atomic<uintptr_t> next_handle{0x1000};
std::atomic<uintptr_t> next_va{0x4000000000ULL};

uintptr_t fresh_handle() {
    return next_handle.fetch_add(0x10, std::memory_order_relaxed);
}

// Driver fault injection. A countdown of N lets N calls through and fails the next one once;
// -1 means never fail.
std::atomic<int> fail_create_in{-1};
std::atomic<int> fail_map_in{-1};
std::atomic<int> fail_unmap_in{-1};
std::atomic<int> fail_sync_in{-1};
std::atomic<int> sync_calls{0};

bool fault_now(std::atomic<int>& countdown) {
    int v = countdown.load(std::memory_order_relaxed);
    while (v >= 0) {
        if (countdown.compare_exchange_weak(v, v == 0 ? -1 : v - 1, std::memory_order_relaxed)) return v == 0;
    }
    return false;
}

// Every virtual page the mock currently has mapped. The real driver rejects a double map and a double
// unmap; the mock counts them so a book-keeping error fails the test instead of passing silently.
std::mutex va_mu;
std::set<uintptr_t> mapped_va;
std::atomic<int> bad_map_calls{0};
std::atomic<int> bad_unmap_calls{0};
}

ze_result_t zeInit(ze_init_flags_t) { return ok; }
ze_result_t zeDriverGet(uint32_t* n, ze_driver_handle_t* d) {
    *n = 1;
    if (d) *d = reinterpret_cast<ze_driver_handle_t>(1);
    return ok;
}
ze_result_t zeDeviceGet(ze_driver_handle_t, uint32_t* n, ze_device_handle_t* d) {
    *n = 2;
    if (d) for (uintptr_t i = 1; i <= 2; ++i) d[i - 1] = reinterpret_cast<ze_device_handle_t>(i);
    return ok;
}
ze_result_t zeDriverGetExtensionProperties(ze_driver_handle_t, uint32_t* n, ze_driver_extension_properties_t*) {
    *n = 0;
    return ok;
}
ze_result_t zeDeviceGetProperties(ze_device_handle_t, ze_device_properties_t* p) {
    std::memset(p, 0, sizeof(*p));
    p->type = ZE_DEVICE_TYPE_GPU;
    p->deviceId = 0xE220;
    p->maxMemAllocSize = 1ULL << 34;
    p->timerResolution = 1000000000ULL;
    p->kernelTimestampValidBits = 64;
    std::strncpy(p->name, "xe-serve-test-gpu", sizeof(p->name) - 1);
    auto* ip = static_cast<ze_device_ip_version_ext_t*>(p->pNext);
    if (ip && ip->stype == ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT) ip->ipVersion = (20u << 22) | (2u << 14);
    return ok;
}
ze_result_t zeDeviceGetMemoryProperties(ze_device_handle_t, uint32_t* n, ze_device_memory_properties_t* p) {
    if (!p) {
        *n = 1;
        return ok;
    }
    if (*n < 1) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    *n = 1;
    p[0].totalSize = 1ULL << 34;
    return ok;
}
ze_result_t zeDeviceGetCommandQueueGroupProperties(ze_device_handle_t, uint32_t* n, ze_command_queue_group_properties_t* p) {
    if (!p) {
        *n = 1;
        return ok;
    }
    if (*n < 1) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    *n = 1;
    p[0].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
    return ok;
}
ze_result_t zeContextCreate(ze_driver_handle_t, const ze_context_desc_t*, ze_context_handle_t* ctx) {
    *ctx = reinterpret_cast<ze_context_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zeContextDestroy(ze_context_handle_t) { return ok; }
ze_result_t zeCommandListCreateImmediate(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*,
                                        ze_command_list_handle_t* cl) {
    *cl = reinterpret_cast<ze_command_list_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zeCommandQueueCreate(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*,
                                 ze_command_queue_handle_t* q) {
    *q = reinterpret_cast<ze_command_queue_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zeCommandListHostSynchronize(ze_command_list_handle_t, uint64_t) {
    sync_calls.fetch_add(1, std::memory_order_relaxed);
    return fault_now(fail_sync_in) ? ZE_RESULT_ERROR_DEVICE_LOST : ok;
}
ze_result_t zeCommandQueueSynchronize(ze_command_queue_handle_t, uint64_t) { return ok; }
ze_result_t zeCommandListDestroy(ze_command_list_handle_t) { return ok; }
ze_result_t zeCommandQueueDestroy(ze_command_queue_handle_t) { return ok; }
ze_result_t zeKernelDestroy(ze_kernel_handle_t) { return ok; }
ze_result_t zeModuleDestroy(ze_module_handle_t) { return ok; }
ze_result_t zeMemFree(ze_context_handle_t, void*) { return ok; }
ze_result_t zeEventPoolCreate(ze_context_handle_t, const ze_event_pool_desc_t*, uint32_t,
                              ze_device_handle_t*, ze_event_pool_handle_t* pool) {
    *pool = reinterpret_cast<ze_event_pool_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zeEventPoolDestroy(ze_event_pool_handle_t) { return ok; }
ze_result_t zeEventCreate(ze_event_pool_handle_t, const ze_event_desc_t*, ze_event_handle_t* ev) {
    *ev = reinterpret_cast<ze_event_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zeEventDestroy(ze_event_handle_t) { return ok; }
ze_result_t zeEventHostSynchronize(ze_event_handle_t, uint64_t) { return ok; }
ze_result_t zeEventHostReset(ze_event_handle_t) { return ok; }
ze_result_t zeEventQueryKernelTimestamp(ze_event_handle_t, ze_kernel_timestamp_result_t* out) {
    *out = {};
    return ok;
}
ze_result_t zeVirtualMemQueryPageSize(ze_context_handle_t, ze_device_handle_t, size_t size, size_t* pagesize) {
    *pagesize = size;
    return ok;
}
ze_result_t zeVirtualMemReserve(ze_context_handle_t, const void*, size_t size, void** out) {
    *out = reinterpret_cast<void*>(next_va.fetch_add((size + 0xfff) & ~uintptr_t(0xfff), std::memory_order_relaxed));
    return ok;
}
ze_result_t zeVirtualMemFree(ze_context_handle_t, const void*, size_t) { return ok; }
ze_result_t zePhysicalMemCreate(ze_context_handle_t, ze_device_handle_t, ze_physical_mem_desc_t*,
                                ze_physical_mem_handle_t* pm) {
    if (fault_now(fail_create_in)) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    *pm = reinterpret_cast<ze_physical_mem_handle_t>(fresh_handle());
    return ok;
}
ze_result_t zePhysicalMemDestroy(ze_context_handle_t, ze_physical_mem_handle_t) { return ok; }
ze_result_t zeVirtualMemMap(ze_context_handle_t, const void* va, size_t, ze_physical_mem_handle_t, size_t,
                            ze_memory_access_attribute_t) {
    if (fault_now(fail_map_in)) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    std::lock_guard<std::mutex> lk(va_mu);
    if (!mapped_va.insert(reinterpret_cast<uintptr_t>(va)).second) {
        bad_map_calls.fetch_add(1, std::memory_order_relaxed);
        return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    }
    return ok;
}
ze_result_t zeVirtualMemUnmap(ze_context_handle_t, const void* va, size_t) {
    if (fault_now(fail_unmap_in)) return ZE_RESULT_ERROR_DEVICE_LOST;
    std::lock_guard<std::mutex> lk(va_mu);
    if (mapped_va.erase(reinterpret_cast<uintptr_t>(va)) == 0) {
        bad_unmap_calls.fetch_add(1, std::memory_order_relaxed);
        return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    }
    return ok;
}

static void test_concurrent_vmem() {
    unsetenv("XE_SERVE_TS_PROFILE");
    std::vector<std::unique_ptr<xe2::L0Runtime>> runtimes;
    runtimes.push_back(std::make_unique<xe2::L0Runtime>(0));
    runtimes.push_back(std::make_unique<xe2::L0Runtime>(1));
    constexpr size_t chunk = 2ULL << 20;
    constexpr size_t range_chunks = 8;
    constexpr int ranges_per_rank = 6;
    for (auto& rt : runtimes) {
        assert(rt->vmem_init(24 * chunk));
        assert(rt->vmem_chunk_bytes() == chunk);
    }

    std::vector<std::vector<int>> ranges(runtimes.size());
    for (size_t r = 0; r < runtimes.size(); ++r) {
        for (int i = 0; i < ranges_per_rank; ++i) {
            ranges[r].push_back(runtimes[r]->vmem_reserve(range_chunks * chunk, nullptr));
        }
    }

    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    for (int tid = 0; tid < 8; ++tid) {
        workers.emplace_back([&, tid] {
            try {
                for (int iter = 0; iter < 300; ++iter) {
                    const size_t ri = (size_t)((tid + iter) & 1);
                    auto& rt = *runtimes[ri];
                    const int range = ranges[ri][(size_t)((tid * 3 + iter) % ranges_per_rank)];
                    const size_t chunks = (size_t)((iter + tid) % range_chunks) + 1;
                    (void)rt.vmem_ensure_mapped(range, chunks * chunk);
                    (void)rt.vmem_available_chunks();
                    (void)rt.vmem_mapped_chunks();
                    (void)rt.vmem_range_mapped_chunks(range);
                    if ((iter % 5) == 0) {
                        const int victim = ranges[ri][(size_t)((tid + iter + 2) % ranges_per_rank)];
                        (void)rt.vmem_unmap_all(victim);
                    }
                    if ((iter % 17) == 0) (void)rt.vmem_set_max_chunks(20 + (size_t)(iter % 4));
                }
            } catch (...) {
                failed.store(true, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : workers) th.join();
    assert(!failed.load(std::memory_order_relaxed));

    for (size_t ri = 0; ri < runtimes.size(); ++ri) {
        auto& rt = *runtimes[ri];
        std::vector<int> owners(rt.vmem_physical_chunks(), 0);
        size_t mapped_total = 0;
        for (int rid : ranges[ri]) {
            const auto& range = rt.vmem_ranges_[(size_t)rid];
            for (size_t c = 0; c < range.mapped_chunks; ++c) {
                const int phys = range.chunk_ids[c];
                assert(phys >= 0 && (size_t)phys < owners.size());
                assert(owners[(size_t)phys]++ == 0);
                ++mapped_total;
            }
        }
        assert(mapped_total == rt.vmem_mapped_chunks());
        assert(rt.vmem_physical_chunks() >= rt.vmem_mapped_chunks());
        assert(rt.vmem_physical_chunks() <= rt.vmem_max_chunks());
    }
}

// Book-keeping must describe the device exactly: every mapped chunk owns one distinct physical page,
// unmapped chunks own none, free pages are unowned, and the mock driver sees the same number of mapped
// virtual pages as the runtime counts.
static size_t check_pool_books(xe2::L0Runtime& rt, const std::vector<int>& ranges) {
    std::vector<int> owners(rt.vmem_physical_chunks(), 0);
    size_t mapped_total = 0;
    for (int rid : ranges) {
        const auto& range = rt.vmem_ranges_[(size_t)rid];
        for (size_t c = 0; c < range.chunk_ids.size(); ++c) {
            if (c < range.mapped_chunks) {
                const int phys = range.chunk_ids[c];
                assert(phys >= 0 && (size_t)phys < owners.size());
                assert(owners[(size_t)phys]++ == 0);
                ++mapped_total;
            } else {
                assert(range.chunk_ids[c] == -1);
            }
        }
    }
    for (int phys : rt.vmem_free_chunks_) assert(owners[(size_t)phys]++ == 0);
    assert(mapped_total == rt.vmem_mapped_chunks());
    assert(rt.vmem_free_chunks_.size() + mapped_total == rt.vmem_physical_chunks());
    {
        std::lock_guard<std::mutex> lk(va_mu);
        assert(mapped_va.size() == mapped_total);
    }
    assert(bad_map_calls.load() == 0 && bad_unmap_calls.load() == 0);
    return mapped_total;
}

struct PoolFixture {
    static constexpr size_t chunk = 2ULL << 20;
    std::unique_ptr<xe2::L0Runtime> rt;
    std::vector<int> ranges;
    PoolFixture(size_t pool_chunks, int n_ranges, size_t range_chunks) : rt(std::make_unique<xe2::L0Runtime>(0)) {
        assert(rt->vmem_init(pool_chunks * chunk));
        for (int i = 0; i < n_ranges; ++i) ranges.push_back(rt->vmem_reserve(range_chunks * chunk, nullptr));
    }
    size_t mapped(int i) const { return rt->vmem_range_mapped_chunks(ranges[(size_t)i]); }
    xe2::L0Runtime::VmemGrow grow(int i, size_t chunks) const { return {ranges[(size_t)i], chunks * chunk}; }
};

// A slot grows K, V, scale and index ranges together. A driver refusal on page N must leave every range as
// it was; before, the pages mapped for the earlier ranges stayed mapped but unaccounted.
static void test_grow_is_all_or_nothing() {
    PoolFixture f(24, 3, 8);
    const auto first = f.grow(0, 2);
    assert(f.rt->vmem_ensure_mapped_all({&first, 1}));
    assert(check_pool_books(*f.rt, f.ranges) == 2);
    const size_t avail = f.rt->vmem_available_chunks();

    // Map fault: A grows 3 pages, then B's first page is refused.
    const xe2::L0Runtime::VmemGrow req[] = {f.grow(0, 5), f.grow(1, 3), f.grow(2, 3)};
    fail_map_in = 3;
    assert(!f.rt->vmem_ensure_mapped_all(req));
    assert(f.rt->vmem_last_failure().find("zeVirtualMemMap") != std::string::npos);
    assert(f.rt->vmem_last_failure().find("0x") != std::string::npos);
    fail_map_in = -1;
    assert(f.mapped(0) == 2 && f.mapped(1) == 0 && f.mapped(2) == 0);
    assert(check_pool_books(*f.rt, f.ranges) == 2);
    assert(f.rt->vmem_available_chunks() == avail);

    // Physical-page fault on the 3rd new page.
    fail_create_in = 2;
    assert(!f.rt->vmem_ensure_mapped_all(req));
    assert(f.rt->vmem_last_failure().find("zePhysicalMemCreate") != std::string::npos);
    assert(f.rt->vmem_last_failure().find("0x") != std::string::npos);
    fail_create_in = -1;
    assert(f.mapped(0) == 2 && f.mapped(1) == 0 && f.mapped(2) == 0);
    assert(check_pool_books(*f.rt, f.ranges) == 2);
    assert(f.rt->vmem_available_chunks() == avail);

    // The same request succeeds once the driver recovers.
    assert(f.rt->vmem_ensure_mapped_all(req));
    assert(f.mapped(0) == 5 && f.mapped(1) == 3 && f.mapped(2) == 3);
    assert(check_pool_books(*f.rt, f.ranges) == 11);
}

// A request the pool cannot hold maps nothing and touches no page.
static void test_short_pool_maps_nothing() {
    PoolFixture f(8, 3, 8);
    const xe2::L0Runtime::VmemGrow req[] = {f.grow(0, 4), f.grow(1, 4), f.grow(2, 1)};
    assert(!f.rt->vmem_ensure_mapped_all(req));
    assert(f.rt->vmem_last_failure().empty());
    assert(f.mapped(0) == 0 && f.mapped(1) == 0 && f.mapped(2) == 0);
    assert(f.rt->vmem_physical_chunks() == 0);
    assert(check_pool_books(*f.rt, f.ranges) == 0);
    const xe2::L0Runtime::VmemGrow fits[] = {f.grow(0, 4), f.grow(1, 4)};
    assert(f.rt->vmem_ensure_mapped_all(fits));
    assert(check_pool_books(*f.rt, f.ranges) == 8);
}

// A refused unmap throws, and the book-keeping still matches the device: the pages already returned stay
// returned and the rest stay owned, so a retry unmaps each page exactly once. Before, the range kept its old
// mapped count and the retry unmapped pages that were already gone.
static void test_unmap_refusal_keeps_books() {
    PoolFixture f(16, 2, 8);
    const auto six = f.grow(0, 6);
    assert(f.rt->vmem_ensure_mapped_all({&six, 1}));
    fail_unmap_in = 2;
    bool threw = false;
    try {
        (void)f.rt->vmem_unmap_all(f.ranges[0]);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    fail_unmap_in = -1;
    assert(threw);
    assert(f.mapped(0) == 4);
    assert(check_pool_books(*f.rt, f.ranges) == 4);
    assert(f.rt->vmem_unmap_all(f.ranges[0]) == 4);
    assert(f.mapped(0) == 0);
    assert(check_pool_books(*f.rt, f.ranges) == 0);
    assert(f.rt->vmem_available_chunks() == 16);
}

// The rollback itself can be refused. The failed grow still reports false and the books stay exact.
static void test_rollback_refusal_keeps_books() {
    PoolFixture f(16, 2, 8);
    const xe2::L0Runtime::VmemGrow req[] = {f.grow(0, 3), f.grow(1, 3)};
    fail_map_in = 3; // A takes 3 pages, B's first page is refused
    fail_unmap_in = 0; // and the rollback's first unmap is refused too
    assert(!f.rt->vmem_ensure_mapped_all(req));
    fail_map_in = -1;
    fail_unmap_in = -1;
    assert(f.mapped(1) == 0);
    const size_t left = check_pool_books(*f.rt, f.ranges);
    assert(left == f.mapped(0) && left > 0);
    assert(f.rt->vmem_unmap_all(f.ranges[0]) == left);
    assert(check_pool_books(*f.rt, f.ranges) == 0);
}

// Snapshot capture and restore hand host buffers to asynchronous copies. When an exception unwinds past the
// owner of those buffers (host memory pressure, a driver error), the copies must be drained first or the
// device writes into freed heap.
static void test_dma_guard_drains_on_unwind() {
    xe2::L0Runtime rt(0);
    sync_calls = 0;
    { const xe2::L0Runtime::DmaUnwindGuard quiet(rt); }
    assert(sync_calls.load() == 0); // a normal exit leaves the sync to the caller

    try {
        const xe2::L0Runtime::DmaUnwindGuard guard(rt);
        throw std::runtime_error("bad_alloc stand-in");
    } catch (const std::runtime_error&) {
    }
    assert(sync_calls.load() == 1);
    assert(!rt.dma_fault_poisoned_);

    // A guard created while another exception is already in flight does not drain for that one.
    struct Outer {
        xe2::L0Runtime& rt;
        ~Outer() { const xe2::L0Runtime::DmaUnwindGuard inner(rt); }
    };
    try {
        const Outer outer{rt};
        throw std::runtime_error("outer");
    } catch (const std::runtime_error&) {
    }
    assert(sync_calls.load() == 1);

    // A list that cannot be drained is marked poisoned so teardown never frees memory the device still uses.
    fail_sync_in = 0;
    try {
        const xe2::L0Runtime::DmaUnwindGuard guard(rt);
        throw std::runtime_error("device lost");
    } catch (const std::runtime_error&) {
    }
    fail_sync_in = -1;
    assert(rt.dma_fault_poisoned_);
}

int main() {
    test_concurrent_vmem();
    std::puts("PASS: unified KV pool concurrent VMEM ownership invariants");
    test_grow_is_all_or_nothing();
    test_short_pool_maps_nothing();
    test_unmap_refusal_keeps_books();
    test_rollback_refusal_keeps_books();
    std::puts("PASS: unified KV pool grow is all-or-nothing and the books survive driver refusals");
    test_dma_guard_drains_on_unwind();
    std::puts("PASS: DMA unwind guard drains copies when an exception leaves their owner");
    return 0;
}
