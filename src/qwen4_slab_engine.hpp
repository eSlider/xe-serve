// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-side bookkeeping for the decode-only cold-KV slab prototype
// (XE_KV_SLAB_TOKENS). No Level-Zero dependency: shared by the engine and the
// CPU cache/LRU test.
//
// Each QSA layer owns a slab of `slots` packed blocks ([slot][2080*Hkv B]) and
// a pinned cold store of `num_groups` packed blocks indexed by compression
// group id. `Q4SlabBlockCache` tracks group -> slot mapping, a per-layer LRU,
// free slots, dirty slots and tail-slot bookkeeping, and emits the ordered list
// of block copy operations the engine executes on the copy engine (BCS).

#include "qwen4_slab_layout.hpp"

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// XE_KV_SLAB_TOKENS: unset / "" / "0" / "off" => 0 (flag disabled). Otherwise a
// strict decimal token count. Validation against the model/context is done by
// q4_slab_validate_config() below.
inline int q4_slab_parse_tokens_env(const char* raw) {
    if (raw == nullptr) return 0;
    if (raw[0] == '\0' || std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0) return 0;
    for (const char* p = raw; *p; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::runtime_error("Fail-closed: XE_KV_SLAB_TOKENS must be a non-negative integer token count (got '" +
                                     std::string(raw) + "')");
        }
    }
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0' || v <= 0 || v > INT_MAX) {
        throw std::runtime_error("Fail-closed: XE_KV_SLAB_TOKENS out of range (got '" + std::string(raw) + "')");
    }
    return static_cast<int>(v);
}

// Prototype guards. The sparse stage1 slab kernel receives 512 selected full
// groups plus a tail block slot in one launch; all of them must be resident
// simultaneously, so the slab needs at least 513 blocks (2052 tokens) even
// though the block layout is valid from 4 tokens. Two modes are supported:
//   - short context: max_seq <= 8192, full linear KV + slab coexist in VRAM;
//   - controlled 131K snapshot handoff: exactly max_seq=131072 and
//     slab tokens=32768 (no linear device KV; prefill in baseline process,
//     load snapshot and decode in slab process).
// Every other pair fails closed. Returns an empty string when acceptable.
inline std::string q4_slab_validate_config(int tokens, int max_seq) {
    if (tokens <= 0) return {};
    if (tokens % kQ4SlabBlockTokens != 0) {
        return "slab tokens must be a multiple of " + std::to_string(kQ4SlabBlockTokens) +
               " (got " + std::to_string(tokens) + ")";
    }
    const int min_blocks = kQ4SlabSelGroups + 1;
    if (tokens / kQ4SlabBlockTokens < min_blocks) {
        return "slab tokens must be >= " + std::to_string(min_blocks * kQ4SlabBlockTokens) +
               " (513 blocks: 512 selected groups + tail slot) so one sparse decode step fits; got " +
               std::to_string(tokens) + " tokens (" + std::to_string(tokens / kQ4SlabBlockTokens) + " blocks)";
    }
    if (max_seq > 8192) {
        if (max_seq != 131072 || tokens != 32768) {
            return "131K snapshot-handoff prototype guard requires max_seq=131072 and XE_KV_SLAB_TOKENS=32768 "
                   "(got max_seq=" + std::to_string(max_seq) + ", tokens=" + std::to_string(tokens) +
                   "); short-context mode is max_seq <= 8192";
        }
        return {};
    }
    if (tokens > max_seq) {
        return "slab tokens (" + std::to_string(tokens) + ") must be <= max_seq (" + std::to_string(max_seq) + ")";
    }
    return {};
}

struct Q4SlabStats {
    uint64_t activations = 0;
    uint64_t decode_tokens = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t tail_hits = 0;
    uint64_t tail_misses = 0;
    uint64_t evictions = 0;
    uint64_t flushes = 0;
    uint64_t fetches = 0;
    uint64_t hot_loaded = 0;
    uint64_t tail_writes = 0;
    uint64_t pack_blocks = 0;
    uint64_t export_blocks = 0;
    uint64_t fetch_exact_checks = 0;
    uint64_t fetch_exact_failures = 0;

    std::string summary() const {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "tokens=%llu hits=%llu misses=%llu tail_hits=%llu tail_misses=%llu "
                      "evictions=%llu flushes=%llu fetches=%llu tail_writes=%llu "
                      "pack_blocks=%llu export_blocks=%llu exact=%llu/%llu",
                      (unsigned long long)decode_tokens, (unsigned long long)hits, (unsigned long long)misses,
                      (unsigned long long)tail_hits, (unsigned long long)tail_misses,
                      (unsigned long long)evictions, (unsigned long long)flushes, (unsigned long long)fetches,
                      (unsigned long long)tail_writes, (unsigned long long)pack_blocks,
                      (unsigned long long)export_blocks, (unsigned long long)fetch_exact_checks,
                      (unsigned long long)fetch_exact_failures);
        return std::string(buf);
    }
};

// One copy-engine operation: when flush is true copy the device block at
// (layer, slot) to cold host block `group`; otherwise copy cold block `group`
// into device slot `slot`. Ops are emitted in execution order (a dirty-victim
// flush always precedes the fetch that overwrites the same slot).
struct Q4SlabCopyOp {
    int slot = -1;
    int group = -1;
    bool flush = false;
};

struct Q4SlabLayerState {
    std::vector<int32_t> group_slot;  // [num_groups] -> slot, -1 = not resident
    std::vector<int32_t> slot_group;  // [num_slots] -> group, -1 = free
    std::vector<uint8_t> dirty;       // [num_slots] 1 = device slot is newer than cold store
    // Intrusive doubly-linked LRU over slot indices (head = MRU, tail = LRU); no node allocations in the hot path.
    std::vector<int32_t> lru_prev;    // [num_slots] toward MRU (more recent), -1 = head
    std::vector<int32_t> lru_next;    // [num_slots] toward LRU (older), -1 = tail
    std::vector<uint8_t> in_lru;
    int lru_head = -1;
    int lru_tail = -1;
    std::vector<int32_t> free_slots;
    int tail_slot = -1;
    int tail_group = -1;
};

class Q4SlabBlockCache {
public:
    void init(int num_layers, int num_slots, int num_groups) {
        if (num_layers <= 0 || num_slots <= 0 || num_groups <= 0)
            throw std::invalid_argument("Q4SlabBlockCache::init: dimensions must be positive");
        num_layers_ = num_layers;
        num_slots_ = num_slots;
        num_groups_ = num_groups;
        layers_.resize((size_t)num_layers);
        for (int l = 0; l < num_layers; ++l) {
            auto& st = layers_[(size_t)l];
            st.group_slot.assign((size_t)num_groups, -1);
            st.slot_group.assign((size_t)num_slots, -1);
            st.dirty.assign((size_t)num_slots, 0);
            st.lru_prev.assign((size_t)num_slots, -1);
            st.lru_next.assign((size_t)num_slots, -1);
            st.in_lru.assign((size_t)num_slots, 0);
            st.lru_head = -1;
            st.lru_tail = -1;
            st.free_slots.clear();
            st.free_slots.reserve((size_t)num_slots);
            for (int s = num_slots - 1; s >= 0; --s) st.free_slots.push_back(s);
            st.tail_slot = -1;
            st.tail_group = -1;
        }
    }

    void reset_layer(int layer) {
        check_layer(layer);
        auto& st = layers_[(size_t)layer];
        std::fill(st.group_slot.begin(), st.group_slot.end(), -1);
        std::fill(st.slot_group.begin(), st.slot_group.end(), -1);
        std::fill(st.dirty.begin(), st.dirty.end(), 0);
        std::fill(st.lru_prev.begin(), st.lru_prev.end(), -1);
        std::fill(st.lru_next.begin(), st.lru_next.end(), -1);
        std::fill(st.in_lru.begin(), st.in_lru.end(), 0);
        st.lru_head = -1;
        st.lru_tail = -1;
        st.free_slots.clear();
        st.free_slots.reserve((size_t)num_slots_);
        for (int s = num_slots_ - 1; s >= 0; --s) st.free_slots.push_back(s);
        st.tail_slot = -1;
        st.tail_group = -1;
    }

    void reset_all() {
        for (int l = 0; l < num_layers_; ++l) reset_layer(l);
    }

    int num_slots() const { return num_slots_; }
    int num_groups() const { return num_groups_; }
    int num_layers() const { return num_layers_; }

    int slot_for_group(int layer, int group) const {
        check_layer(layer);
        check_group(group);
        return layers_[(size_t)layer].group_slot[(size_t)group];
    }

    int group_for_slot(int layer, int slot) const {
        check_layer(layer);
        check_slot(slot);
        return layers_[(size_t)layer].slot_group[(size_t)slot];
    }

    bool is_dirty(int layer, int slot) const {
        check_layer(layer);
        check_slot(slot);
        return layers_[(size_t)layer].dirty[(size_t)slot] != 0;
    }

    int tail_slot(int layer) const {
        check_layer(layer);
        return layers_[(size_t)layer].tail_slot;
    }

    int tail_group(int layer) const {
        check_layer(layer);
        return layers_[(size_t)layer].tail_group;
    }

    // Prepare the slab slot that will receive the current decode position.
    // fresh_group = (pos % 4 == 0): the new block has no cold-store contents yet,
    // so no fetch is emitted. Otherwise the group is fetched from the cold store
    // if it is not resident (e.g. first decode token starting mid-block).
    int prepare_tail(int layer, int group, bool fresh_group, std::vector<Q4SlabCopyOp>& ops, Q4SlabStats& stats) {
        check_layer(layer);
        check_group(group);
        auto& st = layers_[(size_t)layer];
        int slot = st.group_slot[(size_t)group];
        if (fresh_group) {
            if (slot >= 0) {
                throw std::runtime_error("Fail-closed: KV slab fresh tail group " + std::to_string(group) +
                                         " is already mapped at slot " + std::to_string(slot));
            }
            slot = alloc_slot(layer, -1, ops, stats);
            st.group_slot[(size_t)group] = slot;
            st.slot_group[(size_t)slot] = group;
            st.dirty[(size_t)slot] = 0;
        } else if (slot >= 0) {
            ++stats.tail_hits;
        } else {
            ++stats.tail_misses;
            slot = alloc_slot(layer, -1, ops, stats);
            st.group_slot[(size_t)group] = slot;
            st.slot_group[(size_t)slot] = group;
            st.dirty[(size_t)slot] = 0;
            ops.push_back({slot, group, false});
            ++stats.fetches;
        }
        st.tail_slot = slot;
        st.tail_group = group;
        touch(layer, slot);
        return slot;
    }

    void mark_tail_written(int layer, int slot, Q4SlabStats& stats) {
        check_layer(layer);
        check_slot(slot);
        auto& st = layers_[(size_t)layer];
        if (st.slot_group[(size_t)slot] < 0)
            throw std::logic_error("Q4SlabBlockCache::mark_tail_written: slot is free");
        st.dirty[(size_t)slot] = 1;
        ++stats.tail_writes;
    }

    // Map baseline sel_groups[512] (-1 padding) to slab slots in sel_slots[513];
    // sel_slots[512] = tail_slot. The tail slot is pinned (never evicted during
    // this selection) and touched MRU at the end.
    void map_selected(int layer, const int* sel_groups, int n_groups, int tail_slot,
                      std::vector<Q4SlabCopyOp>& ops, int* sel_slots, Q4SlabStats& stats) {
        if (n_groups != kQ4SlabSelGroups)
            throw std::invalid_argument("Q4SlabBlockCache::map_selected: expected 512 groups");
        if (!sel_groups || !sel_slots) throw std::invalid_argument("Q4SlabBlockCache::map_selected: null pointer");
        check_layer(layer);
        check_slot(tail_slot);
        if (layers_[(size_t)layer].slot_group[(size_t)tail_slot] < 0)
            throw std::logic_error("Q4SlabBlockCache::map_selected: tail slot is free");
        auto& st = layers_[(size_t)layer];
        touch(layer, tail_slot);
        for (int i = 0; i < kQ4SlabSelGroups; ++i) {
            const int g = sel_groups[i];
            if (g == -1) {
                sel_slots[i] = -1;
                continue;
            }
            check_group(g);
            int slot = st.group_slot[(size_t)g];
            if (slot >= 0) {
                ++stats.hits;
                touch(layer, slot);
                sel_slots[i] = slot;
            } else {
                ++stats.misses;
                slot = alloc_slot(layer, tail_slot, ops, stats);
                st.group_slot[(size_t)g] = slot;
                st.slot_group[(size_t)slot] = g;
                st.dirty[(size_t)slot] = 0;
                ops.push_back({slot, g, false});
                ++stats.fetches;
                touch(layer, slot);
                sel_slots[i] = slot;
            }
        }
        sel_slots[kQ4SlabSelGroups] = tail_slot;
        touch(layer, tail_slot);
    }

    // Populate the slab with the most recent [first_group, last_group) blocks in
    // cold store (used at activation: "load the hottest tail blocks"). The last
    // group ends up most recently used. Caller must have reset the layer (or
    // otherwise guarantee enough free slots); no evictions are emitted here.
    void load_hot(int layer, int first_group, int last_group,
                  std::vector<Q4SlabCopyOp>& ops, Q4SlabStats& stats) {
        check_layer(layer);
        if (first_group < 0 || last_group <= first_group || last_group > num_groups_)
            throw std::out_of_range("Q4SlabBlockCache::load_hot: group range out of bounds");
        auto& st = layers_[(size_t)layer];
        if ((int)st.free_slots.size() < last_group - first_group)
            throw std::logic_error("Q4SlabBlockCache::load_hot: not enough free slots");
        for (int g = first_group; g < last_group; ++g) {
            if (st.group_slot[(size_t)g] >= 0)
                throw std::logic_error("Q4SlabBlockCache::load_hot: group already mapped");
            const int slot = st.free_slots.back();
            st.free_slots.pop_back();
            st.group_slot[(size_t)g] = slot;
            st.slot_group[(size_t)slot] = g;
            st.dirty[(size_t)slot] = 0;
            ops.push_back({slot, g, false});
            ++stats.fetches;
            ++stats.hot_loaded;
            touch(layer, slot);
        }
    }

    // Emit flush copies for every dirty occupied slot of a layer and clear the
    // dirty flags (the engine must wait for the copy list before reset/discard).
    void flush_all_dirty(int layer, std::vector<Q4SlabCopyOp>& ops, Q4SlabStats& stats) {
        check_layer(layer);
        auto& st = layers_[(size_t)layer];
        for (int slot = 0; slot < num_slots_; ++slot) {
            if (st.slot_group[(size_t)slot] < 0 || !st.dirty[(size_t)slot]) continue;
            ops.push_back({slot, st.slot_group[(size_t)slot], true});
            ++stats.flushes;
            st.dirty[(size_t)slot] = 0;
        }
    }

private:
    void check_layer(int layer) const {
        if (layer < 0 || layer >= num_layers_)
            throw std::out_of_range("Q4SlabBlockCache: layer out of range");
    }
    void check_group(int group) const {
        if (group < 0 || group >= num_groups_)
            throw std::out_of_range("Q4SlabBlockCache: group out of range");
    }
    void check_slot(int slot) const {
        if (slot < 0 || slot >= num_slots_)
            throw std::out_of_range("Q4SlabBlockCache: slot out of range");
    }

    void touch(int layer, int slot) {
        auto& st = layers_[(size_t)layer];
        check_slot(slot);
        if (st.slot_group[(size_t)slot] < 0) return;
        if (st.in_lru[(size_t)slot]) {
            const int prev = st.lru_prev[(size_t)slot];
            const int next = st.lru_next[(size_t)slot];
            if (prev >= 0) st.lru_next[(size_t)prev] = next;
            else st.lru_head = next;
            if (next >= 0) st.lru_prev[(size_t)next] = prev;
            else st.lru_tail = prev;
        }
        st.lru_prev[(size_t)slot] = -1;
        st.lru_next[(size_t)slot] = st.lru_head;
        if (st.lru_head >= 0) st.lru_prev[(size_t)st.lru_head] = slot;
        else st.lru_tail = slot;
        st.lru_head = slot;
        st.in_lru[(size_t)slot] = 1;
    }

    int alloc_slot(int layer, int pinned_slot, std::vector<Q4SlabCopyOp>& ops, Q4SlabStats& stats) {
        auto& st = layers_[(size_t)layer];
        if (!st.free_slots.empty()) {
            const int slot = st.free_slots.back();
            st.free_slots.pop_back();
            return slot;
        }
        // Evict the least recently used slot that is not pinned.
        int victim = st.lru_tail;
        while (victim >= 0 && victim == pinned_slot) victim = st.lru_prev[(size_t)victim];
        if (victim < 0) {
            throw std::runtime_error("Fail-closed: KV slab cache has no evictable slot (capacity " +
                                     std::to_string(num_slots_) + " blocks); sparse decode needs >= 513 slots");
        }
        {
            const int prev = st.lru_prev[(size_t)victim];
            const int next = st.lru_next[(size_t)victim];
            if (prev >= 0) st.lru_next[(size_t)prev] = next;
            else st.lru_head = next;
            if (next >= 0) st.lru_prev[(size_t)next] = prev;
            else st.lru_tail = prev;
            st.lru_prev[(size_t)victim] = -1;
            st.lru_next[(size_t)victim] = -1;
            st.in_lru[(size_t)victim] = 0;
        }
        const int old_group = st.slot_group[(size_t)victim];
        if (old_group < 0) throw std::logic_error("Q4SlabBlockCache: LRU contains a free slot");
        if (st.group_slot[(size_t)old_group] != victim)
            throw std::logic_error("Q4SlabBlockCache: group/slot map mismatch");
        if (st.dirty[(size_t)victim]) {
            ops.push_back({victim, old_group, true});
            ++stats.flushes;
            st.dirty[(size_t)victim] = 0;
        }
        ++stats.evictions;
        st.group_slot[(size_t)old_group] = -1;
        st.slot_group[(size_t)victim] = -1;
        return victim;
    }

    int num_layers_ = 0;
    int num_slots_ = 0;
    int num_groups_ = 0;
    std::vector<Q4SlabLayerState> layers_;
};

}  // namespace xe2
