// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "qwen4_prefix_cache.hpp"

namespace xe2 {

// End-of-prompt snapshot of a request without a Tier-2 system boundary. The target and the optional
// drafter must agree on the snapshot position when it is taken.
class Q4PrefillCheckpoint {
    Q4PrefixCache* cache_;
    const std::vector<int>& prompt_;
    std::span<const Qwen4ImageKey> images_;
    int position_ = 0;          // snapshot length (0: none)
    bool clamp_for_save_ = false;

    template <class Capture>
    void maybe_save(int pos, bool use_mtp, Capture capture) const {
        if (position_ == 0 || pos != position_ || !q4_image_prefix_boundary(images_, pos, use_mtp)) return;
        try {
            const std::vector<int> prefix(prompt_.begin(), prompt_.begin() + position_);
            auto entry = capture(prefix);
            const auto prefix_images = q4_prefix_images(images_, pos);
            entry->images.assign(prefix_images.begin(), prefix_images.end());
            cache_->put(std::move(entry));
        } catch (...) {
            // Snapshotting is opportunistic; the live request can still finish.
        }
    }

public:
    // Where the snapshot goes, and whether the chunking has to bend to reach it:
    //   - a prompt that ends on a natural 64-row boundary: the whole prompt. The end of the last chunk is
    //     already a natural boundary, nothing is forced, and a later prompt that extends this one restores
    //     it. (A strict prefix is required, so an identical repeat of such a prompt cannot use it.)
    //   - a prompt of at most Tier2CheckpointPlan::kTailMargin tokens that does not end on one: the prompt
    //     minus its final token (a restore must forward at least one token for fresh logits), with the last
    //     chunk forced to start there. Such a prompt fits in one chunk, so no other boundary exists.
    //   - any other prompt: no snapshot here. Forcing the last chunk to end at n_prompt - 1 regrouped the
    //     GDN recurrence on every request with a cache budget and changed cold-run outputs that restore
    //     nothing. The Tier-2 tail checkpoint gives the same reuse at a natural boundary instead.
    Q4PrefillCheckpoint(Q4PrefixCache* cache, const std::vector<int>& prompt, int cached_tokens,
                        std::span<const Qwen4ImageKey> images = {})
        : cache_(cache), prompt_(prompt), images_(images) {
        const int length = static_cast<int>(prompt.size());
        if (!cache_ || !cache_->should_save(length, cached_tokens)) return;
        int pos = 0;
        bool clamp = false;
        if (q4_natural_boundary(length, 0)) {
            pos = length;
        } else if (length <= Tier2CheckpointPlan::kTailMargin) {
            pos = length >= 33 ? length - 1 : length;
            clamp = true;
        }
        if (pos > 0 && q4_image_prefix_boundary(images_, pos, false)) {
            position_ = pos;
            clamp_for_save_ = clamp;
        }
    }

    // Chunk size for the chunk starting at `pos`: natural (the caller's cap, bounded by the prompt end)
    // except for a short prompt that still needs its forced save boundary.
    int chunk_size(int pos, int limit) const {
        const int natural = std::min(limit, static_cast<int>(prompt_.size()) - pos);
        if (!clamp_for_save_ || position_ <= pos) return natural;
        return std::min(natural, position_ - pos);
    }

    template <class Engine>
    void save(int pos, Engine& engine, bool use_mtp, int first_token = -1) const {
        if (position_ == 0 || pos != position_ || !q4_image_prefix_boundary(images_, pos, use_mtp)) return;
        const int next = pos < (int)prompt_.size() ? prompt_[pos] : first_token;
        if constexpr (requires { engine.prefix_snapshot_bytes(position_, use_mtp); }) {
            if (engine.prefix_snapshot_bytes(position_, use_mtp) > cache_->max_bytes()) return;
        }
        if constexpr (requires {
            engine.enqueue_async_prefix_entry(*cache_, std::vector<int32_t>{}, use_mtp, 0, std::vector<Qwen4ImageKey>{}, next);
        }) {
            try {
                std::vector<int32_t> prefix(prompt_.begin(), prompt_.begin() + position_);
                const auto prefix_images = q4_prefix_images(images_, pos);
                std::vector<Qwen4ImageKey> imgs(prefix_images.begin(), prefix_images.end());
                engine.enqueue_async_prefix_entry(*cache_, std::move(prefix), use_mtp, 0, std::move(imgs), next);
            } catch (...) {
                // Snapshotting is opportunistic; the live request can still finish.
            }
        } else {
            maybe_save(pos, use_mtp, [&](const auto& prefix) {
                auto entry = engine.capture_prefix_entry(prefix, use_mtp);
                if (use_mtp) entry->mtp_next_token = next;
                return entry;
            });
        }
    }

    template <class Engine, class Drafter>
    void save_dflash(int pos, Engine& engine, Drafter& drafter) const {
        if (position_ == 0 || pos != position_) return;
        if constexpr (requires { engine.prefix_snapshot_bytes(position_, false); drafter.kv_snapshot_bytes(position_); }) {
            if (engine.prefix_snapshot_bytes(position_, false) + drafter.kv_snapshot_bytes(position_) > cache_->max_bytes()) return;
        }
        if constexpr (requires(Engine& e, Drafter& d, Q4PrefixEntry& pe) {
                          e.enqueue_async_prefix_entry_with_tail(*cache_, std::vector<int32_t>{}, false, 0,
                              std::vector<Qwen4ImageKey>{}, -1, size_t{1});
                          e.set_async_prefix_finish_extra(std::function<void(const uint8_t*, Q4PrefixEntry&)>{}, true);
                          e.cancel_async_prefix_entry();
                          e.flush_async_prefix_entry(false);
                          d.begin_async_kv_snapshot(1);
                          d.append_async_kv_snapshot_bcs((uint8_t*)nullptr);
                          d.kv_snapshot_layout(1);
                          Drafter::finish_kv_snapshot_host((const uint8_t*)nullptr, d.kv_snapshot_layout(1), pe.df_k_cache, pe.df_v_cache);
                      }) {
            try {
                const size_t extra = drafter.begin_async_kv_snapshot(position_);
                if (extra > 0) {
                    std::vector<int32_t> prefix(prompt_.begin(), prompt_.begin() + position_);
                    const auto prefix_images = q4_prefix_images(images_, pos);
                    std::vector<Qwen4ImageKey> imgs(prefix_images.begin(), prefix_images.end());
                    uint8_t* tail = engine.enqueue_async_prefix_entry_with_tail(*cache_, std::move(prefix), false, 0,
                        std::move(imgs), -1, extra, {});
                    if (tail) {
                        try {
                            drafter.append_async_kv_snapshot_bcs(tail);
                            const auto layout = drafter.kv_snapshot_layout(position_);
                            engine.set_async_prefix_finish_extra([layout](const uint8_t* src, Q4PrefixEntry& e) {
                                e.has_dflash = true;
                                Drafter::finish_kv_snapshot_host(src, layout, e.df_k_cache, e.df_v_cache);
                            }, true);
                            return;
                        } catch (...) {
                            engine.cancel_async_prefix_entry();
                            throw;
                        }
                    }
                }
            } catch (...) {
                // fall back to the synchronous capture below
            }
        }
        maybe_save(pos, false, [&](const auto& prefix) {
            auto entry = engine.capture_prefix_entry(prefix, false);
            entry->has_dflash = true;
            if constexpr (requires { drafter.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size()); }) {
                drafter.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size());
            } else {
                drafter.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache);
            }
            return entry;
        });
    }
};

} // namespace xe2
