// Copyright 2026 Algorithmiq
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cassert>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "monoprop/MPGraphEncoding.h"

namespace monoprop {

// A layer replays one of two ways, by whether it carries a stored cosine list (pruned_cos_):
//   recompute (nullopt)   — cosine rebuilt from the generator's inverted-index columns at replay: the fold over
//                           [0, fold_limit()), then, in a compacted frame, the stored own-rows part (own_cos_).
//   pruned    (has value) — cosine pre-filtered to a backward-reachable subset, stored explicitly; an
//                           empty stored list is still pruned (replay as nothing, do not recompute).
// Cores are shared and immutable: they hold no eval-time cache. A layer's row frame (RowFrame) and own-rows part are
// attached when its frame closes, after the core is built.

// Cross-rank data is always read verbatim; only the cosine set is ever filtered.
struct LayerTraversal final {
    explicit LayerTraversal(const LayerCore &core,
                            const CosMask *pruned_cos = nullptr,
                            const RowFrame *frame = nullptr,
                            const CosMask *own_cos = nullptr)
        : core_(&core),
          pruned_cos_(pruned_cos),
          frame_(frame),
          own_cos_(own_cos) {
        assert(own_cos == nullptr || frame != nullptr);
    }

    // Reports 0 for recompute layers (no stored cosine); check has_stored_cos() first, or a normally-built
    // graph — every layer of which recomputes — looks like it has no cosine indices at all.
    auto num_cos_inds() const -> size_t { return pruned_cos_ != nullptr ? pruned_cos_->total_count : 0; }

    auto has_stored_cos() const -> bool { return pruned_cos_ != nullptr; }

    // The stored set itself, for readers that need its indices and not just the count; nullptr on a
    // recompute layer.
    auto stored_cos() const -> const CosMask * { return pruned_cos_; }

    auto scaled_count() const -> uint64_t { return core_->scaled_count; }

    //! In a compacted frame: the cosine set's rows of the frame itself, [frame floor, scaled_count()), in the
    //! frame's numbering, frozen when the frame closed; nullptr otherwise.
    auto own_cos() const -> const CosMask * { return own_cos_; }

    //! The bound the inverted-index fold is truncated to: the frame floor when own_cos() holds the rows above it (the
    //! index no longer has them), else scaled_count().
    auto fold_limit() const -> uint64_t { return own_cos_ != nullptr ? frame_->floor : core_->scaled_count; }
    auto generator_words() const -> const std::vector<uint64_t> & { return core_->generator_words; }

    auto cross_rank_rank_count() const -> size_t { return core_->cross_rank.rank_count(); }

    auto cross_rank_sin_send_size(size_t rank) const -> size_t { return core_->cross_rank.sin_send_size(rank); }
    auto cross_rank_sin_recv_size(size_t rank) const -> size_t { return core_->cross_rank.sin_recv_size(rank); }
    auto cross_rank_in_count(size_t rank) const -> size_t { return core_->cross_rank.in_count(rank); }

    auto cross_rank_self_slot() const -> detail::CrossRankSlotView {
        return detail::cross_rank_self_slot(core_->cross_rank);
    }

    // Every slot carrying traffic, ascending, each with its offset. Use this for a sweep.
    template <typename Func>
    auto for_each_occupied_slot(Func &&func) const -> void {
        detail::for_each_occupied_slot(core_->cross_rank, std::forward<Func>(func));
    }

    // The size an array indexed by occupied position needs.
    auto occupied_slot_count() const -> size_t { return detail::cross_rank_occupied_slots(core_->cross_rank); }

    // Resolved once outside the loop: per endpoint would make per-slot work per-term.
    template <typename Func>
    auto for_each_cross_rank_sin_send_range(size_t rank, size_t begin, size_t end, Func &&func) const -> void {
        const auto slot = detail::cross_rank_slot(core_->cross_rank, rank);
        for (size_t idx = begin; idx < end; ++idx) {
            func(idx, detail::slot_sin_send_index(slot, idx));
        }
    }

    template <typename Func>
    auto for_each_cross_rank_sin_recv_range(size_t rank, size_t begin, size_t end, Func &&func) const -> void {
        const auto slot = detail::cross_rank_slot(core_->cross_rank, rank);
        for (size_t idx = begin; idx < end; ++idx) {
            func(idx, detail::slot_sin_recv_index(slot, idx), detail::slot_sin_recv_phase(slot, idx));
        }
    }

    // Both sides of the exchange layout derive from these.
    auto cross_rank() const -> const PackedCrossRankStorage & { return core_->cross_rank; }

    auto gen_coeff() const -> double { return core_->gen_coeff; }
    auto gate_index() const -> size_t { return core_->gate_index; }

    // Rotations (Givens cycles) = sum of per-rank in-counts (one in-entry per rotation). sin_recv_size
    // would double-count self-rank rotations (in+out); empty slots contribute nothing to either.
    auto total_cycles() const -> size_t {
        size_t count = 0;
        for_each_occupied_slot([&count](size_t, const detail::CrossRankSlotView &slot) { count += slot.in_count; });
        return count;
    }

    // Endpoints are counted in+out across ranks. Every endpoint is also in cos_data, so cosine-only
    // indices = num_cos_inds() - total_rotation_endpoints().
    auto total_rotation_endpoints() const -> size_t {
        size_t count = 0;
        for_each_occupied_slot(
            [&count](size_t, const detail::CrossRankSlotView &slot) { count += slot.sin_send_count; });
        return count;
    }

private:
    const LayerCore *core_;
    const CosMask *pruned_cos_;
    const RowFrame *frame_;
    const CosMask *own_cos_;
};

struct Layer final {
    Layer() : core_(std::make_shared<LayerCore>()) {}

    explicit Layer(std::shared_ptr<const LayerCore> core) : core_(std::move(core)) {}
    Layer(std::shared_ptr<const LayerCore> core, CosMask pruned_cos)
        : core_(std::move(core)),
          pruned_cos_(std::move(pruned_cos)) {}

    auto core() const -> const LayerCore & { return *core_; }
    auto shared_core() const -> std::shared_ptr<const LayerCore> { return core_; }
    auto pruned_cos() const -> const CosMask * { return pruned_cos_ ? &*pruned_cos_ : nullptr; }
    //! The row frame the layer was built in; nullptr for none.
    auto frame() const -> const RowFrame * { return frame_.get(); }
    //! In a compacted frame, the cosine set's rows of the frame itself (LayerTraversal::own_cos()); nullptr otherwise.
    auto own_cos() const -> const CosMask * { return own_cos_.get(); }

    auto traversal() const -> LayerTraversal {
        return LayerTraversal(core(), pruned_cos(), frame_.get(), own_cos_.get());
    }

    //! Attach the layer's row frame when it closes, with the own-rows cosine part of a compacted frame (else null);
    //! an own-rows part needs its frame, whose floor bounds the fold.
    auto set_frame(std::shared_ptr<const RowFrame> frame, std::shared_ptr<const CosMask> own_cos) -> void {
        assert(own_cos == nullptr || frame != nullptr);
        frame_ = std::move(frame);
        own_cos_ = std::move(own_cos);
    }

    //! Move the layer onto another core, keeping its frame, own-rows part and stored set.
    auto set_core(std::shared_ptr<const LayerCore> core) -> void { core_ = std::move(core); }

    auto param_index() const -> size_t { return param_index_; }
    auto set_param_index(size_t param_index) -> void { param_index_ = param_index; }

    //! This layer replaying the stored set `pruned_cos` instead of its fold (same core and frame).
    auto with_pruned_cos(CosMask pruned_cos) const -> Layer {
        Layer out = *this;
        out.pruned_cos_ = std::move(pruned_cos);
        return out;
    }

    //! This layer replaying its fold again (same core and frame).
    auto unpruned() const -> Layer {
        Layer out = *this;
        out.pruned_cos_.reset();
        return out;
    }

private:
    std::shared_ptr<const LayerCore> core_;
    size_t param_index_ = 0;
    std::optional<CosMask> pruned_cos_;
    std::shared_ptr<const RowFrame> frame_;
    std::shared_ptr<const CosMask> own_cos_;
};

} // namespace monoprop
