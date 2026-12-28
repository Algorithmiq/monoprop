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

#include <cstddef>
#include <format>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "monoprop/detail/graph/MPGraphLayers.h"
#include "monoprop/detail/graph/MPGraphViews.h"
#include "monoprop/monopropExport.h"

namespace monoprop {

/// Ordered per-rank record of the evolution circuit, one Layer per generator.
class monoprop_EXPORT MPGraph {
private:
    using LayerIterator = std::vector<Layer>::iterator;
    using ConstLayerIterator = std::vector<Layer>::const_iterator;

    bool schrodinger_;
    std::vector<Layer> layers_;
    size_t front_offset_ = 0;
    bool newest_first_; ///< Storage order: a Schrödinger graph stores its newest layer first, every other graph (a
                        ///< Heisenberg graph, or a slice) its oldest. Views derive their build order from it.

    auto active_begin_index() const -> size_t { return front_offset_; }

    auto active_end_index() const -> size_t { return layers_.size(); }

    auto active_begin_iterator() -> LayerIterator {
        return layers_.begin() + static_cast<std::ptrdiff_t>(active_begin_index());
    }

    auto active_end_iterator() -> LayerIterator { return layers_.end(); }

    auto active_begin_iterator() const -> ConstLayerIterator {
        return layers_.begin() + static_cast<std::ptrdiff_t>(active_begin_index());
    }

    auto active_end_iterator() const -> ConstLayerIterator { return layers_.end(); }

    auto append_position() -> LayerIterator { return newest_first_ ? active_begin_iterator() : active_end_iterator(); }

    auto append_layer(Layer layer) -> void { layers_.emplace(append_position(), std::move(layer)); }

    auto checked_layer_offset(size_t layer_idx) const -> size_t {
        if (layer_idx >= layers()) {
            throw LayerIndexOutOfRange(std::format("Layer {} is out of range (layers={})", layer_idx, layers()));
        }
        return active_begin_index() + layer_idx;
    }

public:
    explicit MPGraph(bool schrodinger) : schrodinger_(schrodinger), newest_first_(schrodinger) {}

    /// `layers` in this picture's storage order: newest first for Schrödinger unless `newest_first` says otherwise.
    explicit MPGraph(bool schrodinger, std::vector<Layer> layers, std::optional<bool> newest_first = std::nullopt)
        : schrodinger_(schrodinger),
          layers_(std::move(layers)),
          newest_first_(newest_first.value_or(schrodinger)) {}

    /// gen_coeff and gate_index are written onto `storage` here while it is still mutable, before it is frozen into the
    /// Layer's shared const core; param_index goes onto the Layer, so that relabelling leaves the core shared.
    auto append(std::shared_ptr<LayerCore> storage,
                size_t param_index = 0,
                double gen_coeff = 0.0,
                size_t gate_index = 0) -> void {
        storage->gen_coeff = gen_coeff;
        storage->gate_index = gate_index;
        Layer layer(std::move(storage));
        layer.set_param_index(param_index);
        append_layer(std::move(layer));
    }

    /// Slice the graph at `key` (the number of earliest operations to include); `contract` also removes
    /// the sliced part from this graph.
    auto slice_graph(size_t key, bool contract = false) -> MPGraph;

    auto slice_view(size_t key) const -> MPGraphView;

    auto layers() const -> size_t { return active_end_index() - active_begin_index(); }

    auto get_layer(size_t layer_idx) -> Layer& { return layers_[checked_layer_offset(layer_idx)]; }

    auto get_layer(size_t layer_idx) const -> const Layer& { return layers_[checked_layer_offset(layer_idx)]; }

    auto get_layer_traversal(size_t layer_idx) const -> LayerTraversal { return get_layer(layer_idx).traversal(); }

    /// Non-owning replay view over the active layers, in storage order.
    auto replay_view() const -> MPGraphView { return {layers_, active_begin_index(), layers(), false, !newest_first_}; }

    /// Non-owning view over the active layers in reverse storage order: the window of an adjoint sweep.
    auto reverse_replay_view() const -> MPGraphView {
        return {layers_, active_begin_index(), layers(), true, newest_first_};
    }

    /// Whether the active layers are stored newest first.
    auto newest_first() const -> bool { return newest_first_; }

    auto is_schrodinger() const -> bool { return schrodinger_; }

    /// A normally-built layer stores no cosine set, so the companion cosine-index count cannot come from
    /// the graph: only the operator's inverted index can supply it.
    auto total_cycles() const -> size_t;
    auto storage_memory_usage() const -> GraphMemoryBreakdown;
};
} // namespace monoprop
