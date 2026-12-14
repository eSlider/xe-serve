// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host memory that goes back to the kernel the moment it is freed.
//
// glibc serves allocations from per-thread arenas and, once the dynamic mmap threshold has grown
// (up to 32 MiB), also serves multi-MiB blocks from them. Memory freed inside a non-main arena is
// only returned when it sits at the top of a heap, so a long-lived server that keeps allocating and
// evicting prefix-cache snapshots from several threads ends up holding many GiB of free-but-resident
// arena pages (observed: 156 x 64 MiB arena heaps, ~7 GiB released by a single malloc_trim(0)).
//
// Q4PageAllocator maps every allocation with mmap and unmaps it on free, so the RSS of the prefix
// cache tracks its accounted bytes. It also default-initialises elements on resize: fresh anonymous
// pages are already zero, and the callers overwrite the whole buffer anyway.
//
// q4_release_free_heap() asks glibc to hand back the free pages of every arena (malloc_trim), for the
// buffers that still come from malloc. XE_NO_MALLOC_TRIM=1 turns it off.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <new>
#include <utility>
#include <sys/mman.h>
#include <vector>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace xe2 {

// Slab-backed anonymous mmap pool for page-aligned buffers <= 512 KiB.
// Avoids Linux vm.max_map_count (65,530) exhaustion and per-block mmap/munmap TLB shootdowns
// when long-context Q4CowBuf snapshots allocate tens of thousands of 8 KiB–512 KiB blocks,
// while still returning physical RSS immediately via MADV_DONTNEED (or munmap when a slab empties)
// and guaranteeing freshly zeroed pages on every allocation.
class Q4PageSlabPool {
public:
    static constexpr std::size_t kPageBytes = 4096;
    static constexpr std::size_t kSlabBytes = 8ULL << 20;      // 8 MiB per VMA
    static constexpr std::size_t kMaxSlabAlloc = 512ULL << 10; // <= 512 KiB uses slab; > 512 KiB direct mmap
    static constexpr int kNumClasses = 8;                      // 4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K

    static Q4PageSlabPool& instance() {
        static Q4PageSlabPool pool;
        return pool;
    }

    static int size_class(std::size_t bytes) noexcept {
        if (bytes > kMaxSlabAlloc) return -1;
        int cls = 0;
        std::size_t slot = kPageBytes;
        while (slot < bytes && cls + 1 < kNumClasses) {
            slot <<= 1;
            ++cls;
        }
        return cls;
    }

    static std::size_t class_slot_bytes(int cls) noexcept {
        return kPageBytes << cls;
    }

    void* alloc(std::size_t bytes) {
        if (bytes == 0) return nullptr;
        const int cls = size_class(bytes);
        if (cls < 0) {
            void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) throw std::bad_alloc();
            return p;
        }
        const std::size_t slot_bytes = class_slot_bytes(cls);
        std::lock_guard<std::mutex> lk(mu_);
        auto& bucket = classes_[(std::size_t)cls];
        if (bucket.free_slots.empty()) {
            void* base = ::mmap(nullptr, kSlabBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (base == MAP_FAILED) throw std::bad_alloc();
            const std::size_t n_slots = kSlabBytes / slot_bytes;
            Slab* slab = new Slab{base, cls, 0, n_slots};
            slabs_.emplace(reinterpret_cast<uintptr_t>(base), slab);
            bucket.free_slots.reserve(bucket.free_slots.size() + n_slots);
            auto* b = static_cast<uint8_t*>(base);
            for (std::size_t i = n_slots; i > 0; --i) {
                bucket.free_slots.push_back({b + (i - 1) * slot_bytes, slab});
            }
        }
        auto [ptr, slab] = bucket.free_slots.back();
        bucket.free_slots.pop_back();
        ++slab->live;
        return ptr;
    }

    void dealloc(void* p, std::size_t bytes) noexcept {
        if (p == nullptr || bytes == 0) return;
        const int cls = size_class(bytes);
        if (cls < 0) {
            ::munmap(p, bytes);
            return;
        }
        const std::size_t slot_bytes = class_slot_bytes(cls);
        void* unmap_base = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
            // Slabs are mmap'd at arbitrary page boundaries; find the owning slab via address table.
            Slab* slab = find_slab_locked(addr);
            if (!slab) {
                // Should never happen; avoid leaking if called after static teardown.
                ::madvise(p, slot_bytes, MADV_DONTNEED);
                return;
            }
            if (--slab->live == 0) {
                // Remove all remaining free slots belonging to this slab and unmap the whole 8 MiB VMA.
                auto& free_list = classes_[(std::size_t)cls].free_slots;
                std::size_t dst = 0;
                for (std::size_t i = 0; i < free_list.size(); ++i) {
                    if (free_list[i].second != slab) free_list[dst++] = free_list[i];
                }
                free_list.resize(dst);
                slabs_.erase(reinterpret_cast<uintptr_t>(slab->base));
                unmap_base = slab->base;
                delete slab;
            } else {
                // Immediately release physical pages back to the kernel and guarantee zero-fill on reuse.
                ::madvise(p, slot_bytes, MADV_DONTNEED);
                classes_[(std::size_t)cls].free_slots.push_back({p, slab});
            }
        }
        if (unmap_base) ::munmap(unmap_base, kSlabBytes);
    }

private:
    struct Slab {
        void* base = nullptr;
        int cls = 0;
        std::size_t live = 0;
        std::size_t total = 0;
    };
    struct ClassBucket {
        std::vector<std::pair<void*, Slab*>> free_slots;
    };

    Slab* find_slab_locked(uintptr_t addr) const noexcept {
        auto it = slabs_.upper_bound(addr);
        if (it == slabs_.begin()) return nullptr;
        --it;
        if (addr >= it->first && addr < it->first + kSlabBytes) return it->second;
        return nullptr;
    }

    std::mutex mu_;
    std::array<ClassBucket, kNumClasses> classes_;
    std::map<uintptr_t, Slab*> slabs_;
};

template <class T>
struct Q4PageAllocator {
    using value_type = T;

    Q4PageAllocator() noexcept = default;
    template <class U>
    Q4PageAllocator(const Q4PageAllocator<U>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) throw std::bad_array_new_length();
        return static_cast<T*>(Q4PageSlabPool::instance().alloc(n * sizeof(T)));
    }

    void deallocate(T* p, std::size_t n) noexcept {
        if (p != nullptr && n != 0) Q4PageSlabPool::instance().dealloc(p, n * sizeof(T));
    }

    // Default-initialise instead of value-initialise: mmap pages are zero already.
    template <class U>
    void construct(U* p) noexcept(noexcept(::new (static_cast<void*>(p)) U)) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }

    template <class U>
    bool operator==(const Q4PageAllocator<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const Q4PageAllocator<U>&) const noexcept { return false; }
};

// Byte buffer whose pages are unmapped when it is destroyed.
using Q4PageBytes = std::vector<uint8_t, Q4PageAllocator<uint8_t>>;

inline void q4_release_free_heap() {
#if defined(__GLIBC__)
    static const bool disabled = (std::getenv("XE_NO_MALLOC_TRIM") != nullptr);
    if (!disabled) ::malloc_trim(0);
#endif
}

} // namespace xe2
