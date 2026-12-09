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

#include "monoprop/MPGraph.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include <format>
#include <print>

#include "monoprop/TypeAliases.h"

namespace monoprop {

namespace {

// Erase the dead front prefix only once it is both large and >= half the vector, to bound amortized cost.
auto maybe_compact_layers(std::vector<Layer> &layers, size_t &front_offset) -> void {
    if (front_offset == 0) {
        return;
    }

    if (front_offset >= layers.size()) {
        layers.clear();
        front_offset = 0;
        return;
    }

    if (front_offset >= 4096 && front_offset * 2 >= layers.size()) {
        layers.erase(layers.begin(), layers.begin() + static_cast<std::ptrdiff_t>(front_offset));
        front_offset = 0;
    }
}

auto layer_storage_memory_usage(const LayerCore &storage) -> GraphMemoryBreakdown {
    GraphMemoryBreakdown breakdown;
    breakdown.layer_storage_object_bytes = sizeof(LayerCore);
    breakdown.cross_rank_bytes = detail::cross_rank_storage_bytes(storage.cross_rank);
    breakdown.slot_record_bytes = detail::cross_rank_slot_record_bytes(storage.cross_rank);
    breakdown.layer_cores = 1;
    breakdown.slot_records = storage.cross_rank.rank_count();
    breakdown.occupied_slots = detail::cross_rank_occupied_slots(storage.cross_rank);
    breakdown.cross_rank_endpoints = detail::cross_rank_endpoint_count(storage.cross_rank);
    return breakdown;
}

} // namespace

auto MPGraph::slice_graph(size_t key, bool contract) -> MPGraph {
    std::vector<Layer> sliced_layers;
    const auto k = std::min(key, layers());
    sliced_layers.reserve(k);

    if (newest_first_) {
        const size_t active_end = active_end_index();
        for (size_t i = 0; i < k; ++i) {
            sliced_layers.push_back(layers_[active_end - 1 - i]);
        }

        if (contract && k != 0) {
            layers_.resize(active_end - k);
        }
    }
    else {
        const size_t active_begin = active_begin_index();
        const size_t slice_end = active_begin + k;
        const auto begin = active_begin_iterator();
        sliced_layers.insert(sliced_layers.end(), begin, begin + static_cast<std::ptrdiff_t>(k));

        if (contract && k != 0) {
            front_offset_ = slice_end;
            maybe_compact_layers(layers_, front_offset_);
        }
    }

    // Both pictures slice the oldest k layers, stored oldest first.
    return MPGraph(schrodinger_, std::move(sliced_layers), false);
}

auto MPGraph::slice_view(size_t key) const -> MPGraphView {
    const auto k = std::min(key, layers());
    if (newest_first_) {
        return {layers_, active_end_index() - k, k, true, true};
    }
    return {layers_, active_begin_index(), k, false, true};
}

auto MPGraph::total_cycles() const -> size_t {
    size_t total = 0;
    for (auto it = active_begin_iterator(); it != active_end_iterator(); ++it) {
        total += it->traversal().total_cycles();
    }
    return total;
}

auto MPGraph::storage_memory_usage() const -> GraphMemoryBreakdown {
    GraphMemoryBreakdown breakdown;
    breakdown.layer_descriptor_bytes = layers_.capacity() * sizeof(Layer);

    std::unordered_set<const LayerCore *> seen_storage;
    std::unordered_set<const void *> seen_shared;
    const auto mask_bytes = [](const CosMask &cos) {
        return cos.blocks.capacity() * sizeof(decltype(cos.blocks)::value_type);
    };
    for (auto it = active_begin_iterator(); it != active_end_iterator(); ++it) {
        if (const auto storage = it->shared_core(); storage != nullptr && seen_storage.insert(storage.get()).second) {
            breakdown += layer_storage_memory_usage(*storage);
        }
        // Pruned cos is owned per-layer, not by the shared core, so it accumulates without the dedup.
        if (const CosMask *cos = it->pruned_cos(); cos != nullptr) {
            breakdown.cos_data_bytes += mask_bytes(*cos);
        }
        // Own-rows parts and frames are shared between a graph and its pared copies, so each counts once.
        if (const CosMask *own = it->own_cos(); own != nullptr && seen_shared.insert(own).second) {
            breakdown.cos_data_bytes += mask_bytes(*own);
        }
        if (const RowFrame *frame = it->frame(); frame != nullptr && seen_shared.insert(frame).second) {
            breakdown.row_frame_bytes += sizeof(RowFrame) + (frame->survivors.capacity() * sizeof(TermIndex));
        }
    }

    return breakdown;
}

} // namespace monoprop
