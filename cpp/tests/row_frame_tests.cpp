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

// The pieces blockwise truncation compacts a closed block with: the store, index and row-vector moves, the cosine
// masks a compacted frame keeps, and the row-frame moves replay makes at frame edges (RowFrameSweep.h).

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "GraphBuildHarness.h"
#include "KernelTestSupport.h"
#include "TestUtilities.h"
#include "monoprop/MPGraph.h"
#include "monoprop/TypeAliases.h"
#include "monoprop/algebra/MajoranaAlgebra.h" // indices_to_bitset
#include "monoprop/detail/evolution/CosineRecompute.h"
#include "monoprop/detail/evolution/CosineRecomputeCallbacks.h"
#include "monoprop/detail/evolution/LayerReplay.h"
#include "monoprop/detail/evolution/RowFrameSweep.h"
#include "monoprop/detail/operator/InvertedIndex.h"
#include "monoprop/detail/operator/MPOperator.h"
#include "monoprop/detail/operator/OperatorIndex.h"

using namespace monoprop;
using namespace monoprop::detail;

namespace {

constexpr size_t N = 32;
using MSet = Monomial<N>;

auto bs(const VecZ &modes) -> MSet {
    return indices_to_bitset<N>(modes);
}

// Row r's monomial: distinct for every r < 2^10, and with more set modes than the store's inline width when r is odd.
auto row_monomial(size_t r) -> MSet {
    VecZ modes;
    for (size_t b = 0; b < 10; ++b) {
        if (((r >> b) & 1U) != 0U) {
            modes.push_back(b);
        }
    }
    modes.push_back(10 + (r % 2));
    if (r % 2 == 1) {
        for (size_t m = 12; m < 24; ++m) {
            modes.push_back(m);
        }
    }
    return bs(modes);
}

auto cos_indices(const CosMask &mask) -> std::vector<TermIndex> {
    std::vector<TermIndex> out;
    cos_indices_mask(mask, out);
    return out;
}

// [floor, end) with survivors `kept`, compacted unless `kept` is every row.
auto frame_of(uint64_t floor, uint64_t end, std::vector<TermIndex> kept) -> RowFrame {
    RowFrame frame{.floor = floor, .end = end};
    if (kept.size() != end - floor) {
        frame.survivors = std::move(kept);
        frame.compacted = true;
    }
    return frame;
}

} // namespace

BOOST_AUTO_TEST_SUITE(row_frames)

// compact_tail moves the survivors down over the erased rows, spilled rows included, and the lookup follows them.
BOOST_AUTO_TEST_CASE(operator_index_compact_tail_renumbers_survivors) {
    constexpr size_t num_rows = 9;
    std::vector<MSet> terms;
    for (size_t r = 0; r < num_rows; ++r) {
        terms.push_back(row_monomial(r));
    }
    auto op = kernel_test::make_op<N>(terms);
    auto &store = *op.store;
    BOOST_TEST_REQUIRE(store.indexed_count() == num_rows);
    const std::vector<TermIndex> survivors{3, 5, 6, 8};
    for (const TermIndex r : {2U, 4U, 7U}) {
        store.erase_row(r);
    }
    BOOST_TEST_REQUIRE(store.overflow_size() == 4u); // rows 1, 3, 5 and 7
    store.compact_tail(2, survivors);

    BOOST_TEST(store.size() == 2 + survivors.size());
    BOOST_TEST(store.overflow_size() == 3u); // removed row 7's spill went with it
    BOOST_TEST(store.indexed_count() == store.size());
    for (size_t r = 0; r < 2; ++r) {
        BOOST_TEST((store.row(r) == row_monomial(r)));
        BOOST_TEST(store.find(row_monomial(r)).value_or(num_rows) == r);
    }
    for (size_t k = 0; k < survivors.size(); ++k) {
        BOOST_TEST_CONTEXT("survivor " << k) {
            BOOST_TEST((store.row(2 + k) == row_monomial(survivors[k])));
            BOOST_TEST(store.find(row_monomial(survivors[k])).value_or(num_rows) == 2 + k);
        }
    }
    for (const size_t r : {2U, 4U, 7U}) {
        BOOST_TEST(!store.find(row_monomial(r)).has_value());
    }
    // The store grows again from the compacted end.
    store.push_back(row_monomial(2));
    BOOST_TEST(store.size() == 7u);
    BOOST_TEST((store.row(6) == row_monomial(2)));
}

// Removing most spilled rows leaves the spill map's buckets sized for all of them until release_slack().
BOOST_AUTO_TEST_CASE(operator_index_release_slack_shrinks_the_spill_map) {
    constexpr size_t num_rows = 1024; // half of them spilled
    std::vector<MSet> terms;
    for (size_t r = 0; r < num_rows; ++r) {
        terms.push_back(row_monomial(r));
    }
    auto op = kernel_test::make_op<N>(terms);
    auto &store = *op.store;
    std::vector<TermIndex> survivors;
    for (size_t r = 0; r < num_rows; ++r) {
        if (r % 64 == 1) {
            survivors.push_back(static_cast<TermIndex>(r));
        }
        else {
            store.erase_row(r);
        }
    }
    store.compact_tail(0, survivors);
    BOOST_TEST_REQUIRE(store.overflow_size() == survivors.size());
    BOOST_TEST_REQUIRE(store.overflow_buckets() >= num_rows / 2);

    store.release_slack();

    BOOST_TEST(store.overflow_buckets() <= 4 * survivors.size());
    BOOST_TEST(store.slack_copy_bytes() == 0u);
    for (size_t k = 0; k < survivors.size(); ++k) {
        BOOST_TEST((store.row(k) == row_monomial(survivors[k])));
        BOOST_TEST(store.find(row_monomial(survivors[k])).value_or(num_rows) == k);
    }
}

// Truncating the index and appending the compacted rows gives the index a rebuild of the compacted store would, in
// dense and sparse columns alike.
BOOST_AUTO_TEST_CASE(inverted_index_truncate_then_append_matches_rebuild) {
    const MSet rare = bs({30}); // a mode row_monomial() never sets
    for (const size_t floor : {0U, 37U, 64U, 128U, 150U}) {
        BOOST_TEST_CONTEXT("floor " << floor) {
            std::vector<MSet> rows;
            for (size_t r = 0; r < 200; ++r) {
                rows.push_back(row_monomial(r));
            }
            // Few enough set rows to stay sparse, on both sides of the cut: the first row dropped, and the last kept.
            rows[floor] |= rare;
            if (floor > 0) {
                rows[floor - 1] |= rare;
            }
            std::vector<MSet> compacted(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(floor));
            for (size_t r = floor + 1; r < rows.size(); r += 3) {
                compacted.push_back(rows[r]);
            }
            InvertedIndex<N> index;
            index.rebuild(rows);
            size_t sparse_columns = 0;
            for (size_t c = 0; c < InvertedIndex<N>::kNumColumns; ++c) {
                sparse_columns += !index.column_is_dense(c) && !index.sparse_column_rows(c).empty() ? 1 : 0;
            }
            BOOST_TEST_REQUIRE(sparse_columns == 1u);
            static_cast<void>(index.row_parity_words()); // the lazy parity words are clipped too
            index.truncate(floor);
            BOOST_TEST(index.rows() == floor);
            index.append_rows(compacted, floor, compacted.size() - floor);

            InvertedIndex<N> rebuilt;
            rebuilt.rebuild(compacted);
            BOOST_TEST_REQUIRE(index.rows() == rebuilt.rows());
            for (size_t c = 0; c < InvertedIndex<N>::kNumColumns; ++c) {
                BOOST_TEST_CONTEXT("column " << c) {
                    BOOST_TEST(kernel_test::column_rows(index, c) == kernel_test::column_rows(rebuilt, c),
                               boost::test_tools::per_element());
                }
            }
            const uint64_t *parity = index.row_parity_words();
            bool parity_matches = true;
            for (size_t i = 0; i < compacted.size(); ++i) {
                parity_matches &= (((parity[i >> 6] >> (i & 63U)) & 1U) != 0) == ((compacted[i].count() & 1U) != 0);
            }
            BOOST_TEST(parity_matches);
        }
    }
}

// Row vectors move with their rows; a vector shorter than the store keeps its implicit zero tail.
BOOST_AUTO_TEST_CASE(compact_row_values_moves_survivors) {
    const std::vector<TermIndex> survivors{3, 5, 7};
    std::vector<double> full{0, 1, 2, 3, 4, 5, 6, 7};
    compact_row_values(full, 2, survivors);
    BOOST_TEST(full == (std::vector<double>{0, 1, 3, 5, 7}), boost::test_tools::per_element());

    std::vector<double> short_of_last{0, 1, 2, 3, 4, 5};
    compact_row_values(short_of_last, 2, survivors);
    BOOST_TEST(short_of_last == (std::vector<double>{0, 1, 3, 5}), boost::test_tools::per_element());

    std::vector<double> below_floor{0, 1};
    compact_row_values(below_floor, 2, survivors);
    BOOST_TEST(below_floor == (std::vector<double>{0, 1}), boost::test_tools::per_element());
}

BOOST_AUTO_TEST_CASE(append_cos_mask_merges_a_shared_word) {
    CosMask head{.blocks = {{0, 0b1}, {64, 0b10}}, .total_count = 2};
    const CosMask tail{.blocks = {{64, 0b100}, {128, 0b1}}, .total_count = 2};
    append_cos_mask(head, tail);
    BOOST_TEST(cos_indices(head) == (std::vector<TermIndex>{0, 65, 66, 128}), boost::test_tools::per_element());
    BOOST_TEST(head.blocks.size() == 3u);
    BOOST_TEST(head.total_count == 4u);

    CosMask empty;
    append_cos_mask(empty, tail);
    BOOST_TEST(cos_indices(empty) == cos_indices(tail), boost::test_tools::per_element());
}

// A layer's own-rows part is its full cosine set at or above the floor, and the fold below the floor plus that part is
// the whole set, in order.
BOOST_AUTO_TEST_CASE(own_rows_cos_mask_is_the_full_set_above_the_floor) {
    constexpr size_t num_modes = 8;
    const auto data = test_utils::load_case_data<num_modes>("random_exact.msgpack");
    auto sim = test_utils::build_simulator<num_modes>(data);
    sim.build_graph(data.majoranas, data.param_inds, data.gen_coeffs);
    const auto &graph = sim.graph();
    const auto &index = sim.mp_op().inverted_index();
    BOOST_TEST_REQUIRE(graph.layers() > 0u);
    for (size_t l = 0; l < graph.layers(); ++l) {
        const auto lt = graph.get_layer_traversal(l);
        const auto full = cos_indices(full_cos_mask<num_modes>(index, lt, Basis::Majorana));
        const size_t rows = lt.scaled_count();
        BOOST_TEST_REQUIRE(rows > 0u);
        for (const size_t floor : {size_t{0}, rows / 3, size_t{64}, rows - 1, rows, rows + 70}) {
            BOOST_TEST_CONTEXT("layer " << l << ", floor " << floor) {
                const CosMask own = own_rows_cos_mask<num_modes>(index, lt, Basis::Majorana, floor);
                std::vector<TermIndex> above;
                std::ranges::copy_if(full, std::back_inserter(above), [floor](TermIndex i) { return i >= floor; });
                BOOST_TEST(cos_indices(own) == above, boost::test_tools::per_element());
                BOOST_TEST(own.total_count == above.size());

                CosMask below = fold_to_cos_mask<num_modes>(
                    make_fold_cache<num_modes>(index,
                                               generator_from_words<num_modes>(lt.generator_words()),
                                               std::min(floor, rows),
                                               Basis::Majorana));
                append_cos_mask(below, own);
                BOOST_TEST(cos_indices(below) == full, boost::test_tools::per_element());
            }
        }
    }
}

// A layer keeps the frame and own-rows part set_frame() gives it, and its fold stops at the frame floor only when it
// has an own-rows part: below the floor the index still has the rows, above it only the frozen part does.
BOOST_AUTO_TEST_CASE(set_frame_bounds_the_fold_by_the_own_rows_part) {
    auto core = test_utils::core_with_gate(0);
    core->scaled_count = 9;
    Layer layer(core);
    BOOST_TEST(layer.traversal().fold_limit() == 9u);

    const auto frame = std::make_shared<const RowFrame>(frame_of(4, 9, {4, 6, 8}));
    layer.set_frame(frame, nullptr);
    BOOST_TEST(layer.frame() == frame.get());
    BOOST_TEST(layer.own_cos() == nullptr);
    BOOST_TEST(layer.traversal().own_cos() == nullptr);
    BOOST_TEST(layer.traversal().fold_limit() == 9u);

    const auto own = std::make_shared<const CosMask>(CosMask{.blocks = {{0, 0b1010000}}, .total_count = 2});
    layer.set_frame(frame, own);
    BOOST_TEST(layer.own_cos() == own.get());
    BOOST_TEST(layer.traversal().own_cos() == own.get());
    BOOST_TEST(layer.traversal().fold_limit() == 4u);
}

// Frame floor 2, end 7, survivors {3, 5, 6}: the moves between a frame's numbering and the final one.
BOOST_AUTO_TEST_CASE(frame_edge_moves_on_a_compacted_frame) {
    const RowFrame frame = frame_of(2, 7, {3, 5, 6});
    BOOST_TEST(frame.kept_end() == 5u);
    BOOST_TEST(frame.source(1) == 5u);

    const std::vector<double> in{10, 11, 12, 13, 14};
    std::vector<double> x{-1, -2, -3, -4, -5, -6, -7};
    frames::inject(x, frame, in);
    BOOST_TEST(x == (std::vector<double>{-1, -2, 0, 12, 0, 13, 14}), boost::test_tools::per_element());

    frames::gather<double>(x, frame);
    BOOST_TEST(std::vector<double>(x.begin(), x.begin() + 5) == (std::vector<double>{-1, -2, 12, 13, 14}),
               boost::test_tools::per_element());

    const std::vector<double> fill{20, 22}; // one value per retired row: 2 and 4
    frames::ungather<double>(x, frame, fill);
    BOOST_TEST(x == (std::vector<double>{-1, -2, 20, 12, 22, 13, 14}), boost::test_tools::per_element());
    frames::gather<double>(x, frame);
    frames::ungather<double>(x, frame); // without a fill, the retired rows come back zero
    BOOST_TEST(x == (std::vector<double>{-1, -2, 0, 12, 0, 13, 14}), boost::test_tools::per_element());

    std::vector<double> out(5, -9.0);
    frames::eject(x, frame, out);
    BOOST_TEST(out == (std::vector<double>{-9, -9, 12, 13, 14}), boost::test_tools::per_element());
}

BOOST_AUTO_TEST_CASE(frame_edge_moves_on_an_identity_frame) {
    const RowFrame frame = frame_of(2, 5, {2, 3, 4});
    BOOST_TEST(!frame.compacted);
    BOOST_TEST(frame.kept_end() == 5u);

    const std::vector<double> in{10, 11, 12, 13}; // rows past the input's end read as zero
    std::vector<double> x{-1, -2, -3, -4, -5};
    frames::inject(x, frame, in);
    BOOST_TEST(x == (std::vector<double>{-1, -2, 12, 13, 0}), boost::test_tools::per_element());
    frames::gather<double>(x, frame);
    frames::ungather<double>(x, frame);
    BOOST_TEST(x == (std::vector<double>{-1, -2, 12, 13, 0}), boost::test_tools::per_element());
    std::vector<double> out(5, -9.0);
    frames::eject(x, frame, out);
    BOOST_TEST(out == (std::vector<double>{-9, -9, 12, 13, 0}), boost::test_tools::per_element());
}

BOOST_AUTO_TEST_CASE(row_across_maps_rows_over_an_edge) {
    const RowFrame left = frame_of(2, 7, {3, 5, 6});
    const RowFrame next = frame_of(5, 9, {5, 6, 7, 8});
    // With build time, leaving `left` gathers it.
    const frames::Edge forward{.leave = &left, .enter = &next};
    BOOST_TEST(frames::row_across(1, forward, true) == 1u);
    BOOST_TEST(frames::row_across(3, forward, true) == 2u);
    BOOST_TEST(frames::row_across(6, forward, true) == 4u);
    BOOST_TEST(frames::row_across(4, forward, true) == frames::row_checkpointed);
    // Against it, from `next` into `left`: next's rows come back from a checkpoint, left's kept rows go back up.
    const frames::Edge backward{.leave = &next, .enter = &left};
    BOOST_TEST(frames::row_across(1, backward, false) == 1u);
    BOOST_TEST(frames::row_across(3, backward, false) == 5u);
    BOOST_TEST(frames::row_across(5, backward, false) == frames::row_checkpointed);
}

BOOST_AUTO_TEST_CASE(frame_checkpoints_are_last_in_first_out) {
    const std::vector<double> x{1, 2, 3, 4};
    const auto top = [](const frames::FrameCheckpoints &saved) { return VecD(saved.top().begin(), saved.top().end()); };
    frames::FrameCheckpoints saved;
    saved.push(x, frame_of(0, 4, {1, 3})); // retires rows 0 and 2
    saved.push(x, frame_of(1, 4, {2}));    // retires rows 1 and 3
    BOOST_TEST(top(saved) == (VecD{2, 4}), boost::test_tools::per_element());
    saved.pop();
    BOOST_TEST(top(saved) == (VecD{1, 3}), boost::test_tools::per_element());
    saved.pop();
    BOOST_TEST(saved.marks.empty());
    BOOST_TEST(saved.values.empty());
}

namespace {

/*
 * Four layers in build order, two per frame: A, a compacted [2, 7) keeping {3, 5, 6}, then B, a compacted [5, 9)
 * keeping {6, 8}. Final rows: 0-1 unframed, 2-4 A's, 5-6 B's.
 */
struct TwoFrames {
    std::shared_ptr<const RowFrame> a = std::make_shared<const RowFrame>(frame_of(2, 7, {3, 5, 6}));
    std::shared_ptr<const RowFrame> b = std::make_shared<const RowFrame>(frame_of(5, 9, {6, 8}));
    MPGraph graph;

    explicit TwoFrames(bool schrodinger) : graph(test_utils::graph_with_gates(schrodinger, 4)) { set_frames(); }

    // Give B's layers `frame` instead.
    auto set_b(RowFrame frame) -> void {
        b = std::make_shared<const RowFrame>(std::move(frame));
        set_frames();
    }

    auto set_frames() -> void {
        for (size_t built = 0; built < 4; ++built) {
            graph.get_layer(graph.newest_first() ? 3 - built : built).set_frame(built < 2 ? a : b, nullptr);
        }
    }

    // The frame of the layer built `built`-th.
    [[nodiscard]] auto frame_built(size_t built) const -> const RowFrame & { return built < 2 ? *a : *b; }
};

} // namespace

// The layers of one frame share it, so its bytes count once, and total_bytes() includes them.
BOOST_AUTO_TEST_CASE(graph_memory_counts_each_row_frame_once) {
    for (const bool schrodinger : {false, true}) {
        BOOST_TEST_CONTEXT("schrodinger " << schrodinger) {
            const auto unframed = test_utils::graph_with_gates(schrodinger, 4).storage_memory_usage();
            BOOST_TEST(unframed.row_frame_bytes == 0u);

            TwoFrames g(schrodinger);
            const auto bytes = [](const RowFrame &frame) {
                return sizeof(RowFrame) + (frame.survivors.capacity() * sizeof(TermIndex));
            };
            auto framed = g.graph.storage_memory_usage();
            BOOST_TEST(framed.row_frame_bytes == bytes(*g.a) + bytes(*g.b));
            BOOST_TEST(framed.total_bytes() == unframed.total_bytes() + framed.row_frame_bytes);

            // Shards add up.
            const size_t one = framed.row_frame_bytes;
            framed += g.graph.storage_memory_usage();
            BOOST_TEST(framed.row_frame_bytes == 2 * one);

            // An identity frame lists no survivors.
            g.set_b(frame_of(5, 7, {5, 6}));
            BOOST_TEST(g.graph.storage_memory_usage().row_frame_bytes == bytes(*g.a) + sizeof(RowFrame));
        }
    }
}

BOOST_AUTO_TEST_CASE(frame_sweep_finds_the_edges_in_both_storage_orders) {
    for (const bool schrodinger : {false, true}) {
        BOOST_TEST_CONTEXT("schrodinger " << schrodinger) {
            const TwoFrames g(schrodinger);
            const MPGraphView view = g.graph.replay_view();
            BOOST_TEST(view.build_order() == !schrodinger);
            for (const bool down : {false, true}) {
                const frames::FrameSweep sweep(view, down);
                BOOST_TEST(sweep.active());
                BOOST_TEST(sweep.with_build_time() == (view.build_order() != down));
                BOOST_TEST(sweep.width(7) == 9u);
                BOOST_TEST(sweep.first_floor(7) == 2u);
                const RowFrame *first = sweep.with_build_time() ? g.a.get() : g.b.get();
                const RowFrame *second = sweep.with_build_time() ? g.b.get() : g.a.get();
                BOOST_TEST((sweep.edge(0).leave == nullptr && sweep.edge(0).enter == first));
                BOOST_TEST((sweep.edge(1).leave == nullptr && sweep.edge(1).enter == nullptr));
                BOOST_TEST((sweep.edge(2).leave == first && sweep.edge(2).enter == second));
                BOOST_TEST((sweep.edge(4).leave == second && sweep.edge(4).enter == nullptr));
            }
        }
    }
    const MPGraph plain = test_utils::graph_with_gates(false, 3);
    const MPGraphView view = plain.replay_view();
    BOOST_TEST(!frames::FrameSweep(view, false).active());
    BOOST_TEST(frames::FrameSweep(view, false).first_floor(5) == 5u);
}

/*
 * Each layer doubles (built 0, 1) or triples (built 2, 3) every row its frame's numbering holds, [0, frame end). A
 * final row then picks up the factors of the layers of its own frame and of every later one, whichever way the sweep
 * runs: inputs and outputs are in the final numbering. Factors are exact, so both orders agree bitwise.
 */
BOOST_AUTO_TEST_CASE(frame_sweep_round_trips_the_final_numbering) {
    const std::vector<double> in{1, 2, 3, 4, 5, 6, 7};
    // Final row -> the first layer (build order) that sees it: rows 0-4 every layer, 5-6 only B's.
    const std::vector<double> expected{36, 72, 108, 144, 180, 54, 63};
    for (const bool schrodinger : {false, true}) {
        const TwoFrames g(schrodinger);
        for (const bool reverse_view : {false, true}) {
            const MPGraphView view = reverse_view ? g.graph.reverse_replay_view() : g.graph.replay_view();
            for (const bool down : {false, true}) {
                BOOST_TEST_CONTEXT("schrodinger " << schrodinger << ", reverse view " << reverse_view << ", down "
                                                  << down) {
                    const size_t layers = view.layers();
                    std::vector<size_t> stepped;
                    const VecD result = frames::sweep(in, view, down, [&](VecD &x, size_t p) {
                        const size_t i = down ? layers - 1 - p : p;
                        const Layer &layer = view.get_layer(i);
                        const size_t built = layer.core().gate_index;
                        BOOST_TEST(layer.frame() == &g.frame_built(built));
                        BOOST_TEST(x.size() >= layer.frame()->end);
                        const double factor = built < 2 ? 2.0 : 3.0;
                        for (size_t r = 0; r < layer.frame()->end; ++r) {
                            x[r] *= factor;
                        }
                        stepped.push_back(built);
                    });
                    BOOST_TEST(stepped.size() == layers);
                    BOOST_TEST(result == expected, boost::test_tools::per_element());
                }
            }
        }
    }
}

// A view of the older frame alone sweeps that frame's kept rows and carries the later rows through unchanged, though
// the frame's own numbering reuses their places.
BOOST_AUTO_TEST_CASE(frame_sweep_carries_rows_past_the_views_last_frame) {
    for (const bool schrodinger : {false, true}) {
        const TwoFrames g(schrodinger);
        const MPGraphView view = g.graph.slice_view(2);
        for (const bool down : {false, true}) {
            BOOST_TEST_CONTEXT("schrodinger " << schrodinger << ", down " << down) {
                const auto twice = [&](VecD &x, size_t) {
                    std::for_each(x.begin(), x.begin() + g.a->end, [](double &v) { v *= 2.0; });
                };
                // An input ending short of the frame's last kept row comes back at its own length.
                BOOST_TEST(frames::sweep({1, 2, 3, 4}, view, down, twice) == (VecD{4, 8, 12, 16}),
                           boost::test_tools::per_element());
                BOOST_TEST(frames::sweep({1, 2, 3, 4, 5}, view, down, twice) == (VecD{4, 8, 12, 16, 20}),
                           boost::test_tools::per_element());
                BOOST_TEST(frames::sweep({1, 2, 3, 4, 5, 6, 7}, view, down, twice) == (VecD{4, 8, 12, 16, 20, 6, 7}),
                           boost::test_tools::per_element());
            }
        }
    }
}

// Whichever way the sweep runs, a frame's kept rows are still at hand for the reverse pass, so only its retired rows
// are saved.
BOOST_AUTO_TEST_CASE(a_forward_sweep_saves_only_retired_rows) {
    const RowFrame compacted = frame_of(2, 7, {3, 5, 6});
    const RowFrame identity = frame_of(2, 5, {2, 3, 4});
    const VecD in{0, 1, 2, 3, 4, 5, 6};
    for (const bool with_build_time : {false, true}) {
        BOOST_TEST_CONTEXT("with build time " << with_build_time) {
            VecD x = in;
            VecD out(5, 0.0);
            frames::FrameCheckpoints saved;
            frames::cross_edge(x, {.leave = &identity}, with_build_time, in, out, &saved);
            BOOST_TEST(saved.marks.empty());
            frames::cross_edge(x, {.leave = &compacted}, with_build_time, in, out, &saved);
            BOOST_TEST(saved.values == (VecD{2, 4}), boost::test_tools::per_element());
        }
    }
}

/*
 * A layer's record holds the rows the layer below rotated where the operator has them after the edge between the two.
 * The rows the reverse pass takes back at that edge are left out: with build time the retired ones, against it every
 * row of the frame left.
 */
BOOST_AUTO_TEST_CASE(pre_layer_records_follow_the_rows_across_an_edge) {
    const auto rotating = [](const VecZ &rows) {
        std::vector<CrossRankPartnerData> partners(2);
        auto &partner = partners[1];
        partner.sin_send_indices.assign(rows.begin(), rows.end());
        for (const size_t row : rows) {
            partner.sin_recv_entries.push_back({row, 1});
        }
        partner.in_count = rows.size();
        return build_layer_storage_unified(partners, /*my_rank=*/0);
    };
    const VecD op{100, 101, 102, 103, 104, 105, 106, 107, 108};
    for (const bool schrodinger : {false, true}) {
        BOOST_TEST_CONTEXT("schrodinger " << schrodinger) {
            TwoFrames g(schrodinger);
            // Layer 0 and 1 share the frame left at edge 2: A, keeping {3, 5, 6} of [2, 7), or B's [5, 9).
            g.graph.get_layer(0).set_core(rotating({1, 6}));
            g.graph.get_layer(1).set_core(rotating(schrodinger ? VecZ{0, 3, 6} : VecZ{0, 3, 4, 6}));
            const MPGraphView view = g.graph.replay_view();
            const frames::FrameSweep sweep(view, false);
            const std::vector<uint8_t> wanted{0,
                                              replay::kRecordRotationsBelow,
                                              replay::kRecordRotationsBelow | replay::kRecordCosineSet,
                                              0};
            const LayerCosIndices cos_inds = [](size_t layer, std::vector<TermIndex> &out) {
                BOOST_TEST(layer == 2u);
                out.push_back(8);
            };

            replay::CosRecords records;
            replay::reset_records(records, view.layers());
            for (size_t i = 0; i < view.layers(); ++i) {
                replay::record_pre_layer(records,
                                         wanted,
                                         view,
                                         cos_inds,
                                         i,
                                         op,
                                         sweep.edge(i),
                                         sweep.with_build_time());
            }
            replay::close_records(records, view.layers());

            // Layer 1 follows no edge. Layer 2 with build time: 3 and 6 went down to 2 and 4, and 4 is retired. Against
            // it: 3 went up to A's row 5, and 6 is one of B's.
            const std::vector<TermIndex> rows =
                schrodinger ? std::vector<TermIndex>{1, 6, 0, 5, 8} : std::vector<TermIndex>{1, 6, 0, 2, 4, 8};
            BOOST_TEST(records.indices == rows, boost::test_tools::per_element());
            BOOST_TEST_REQUIRE(records.values.size() == rows.size());
            for (size_t k = 0; k < rows.size(); ++k) {
                BOOST_TEST(records.values[k] == op[rows[k]]);
            }
            BOOST_TEST(replay::layer_record_in(records, 0).count == 0u);
            BOOST_TEST(replay::layer_record_in(records, 1).count == 2u);
            const auto across = replay::layer_record_in(records, 2);
            BOOST_TEST(across.count == rows.size() - 2);
            BOOST_TEST(across.indices == records.indices.data() + 2);
            BOOST_TEST(replay::layer_record_in(records, 3).count == 0u);
        }
    }
}

/*
 * The gradient's two passes: a forward sweep that saves the frames it leaves, then a reverse pass across the same edges
 * that undoes each layer on the operator and applies it to the state. Before undoing a layer the operator must hold
 * what the forward sweep left there, retired rows included, and the state what a plain sweep the other way has there.
 * Each layer rotates the rows of its frame's numbering by one, so values cross the frame floor and the retired rows end
 * up nonzero, and scales them by its own power of two, so undoing it is exact. The operator may also end short of the
 * last kept row, and the state input be sparse.
 */
BOOST_AUTO_TEST_CASE(reverse_pass_recovers_the_forward_sweep) {
    const VecD full_op{1, 2, 3, 4, 5, 6, 7};
    const VecD state_values{11, 0, 13, 0, 15, 16, 0};
    const std::vector<TermIndex> state_rows{0, 2, 4, 5};
    const VecD state_nonzero{11, 13, 15, 16};
    for (const bool compact_b : {true, false}) {
        for (const auto &[schrodinger, short_op, sparse] : std::vector<std::array<bool, 3>>{{false, false, false},
                                                                                            {false, true, true},
                                                                                            {true, false, false},
                                                                                            {true, false, true},
                                                                                            {true, true, false}}) {
            const VecD op_in(full_op.begin(), full_op.end() - (short_op ? 1 : 0));
            const EvalState state_in = sparse ? EvalState::sparse(state_values.size(), state_rows, state_nonzero)
                                              : EvalState::dense(state_values);
            TwoFrames g(schrodinger);
            if (!compact_b) {
                g.set_b(frame_of(5, 7, {5, 6}));
            }
            const MPGraphView view = g.graph.replay_view();
            const size_t layers = view.layers();
            for (const bool down : {false, true}) {
                BOOST_TEST_CONTEXT("compact B " << compact_b << ", schrodinger " << schrodinger << ", short op "
                                                << short_op << ", sparse " << sparse << ", down " << down) {
                    const auto layer_at = [&](size_t p) -> const Layer & {
                        return view.get_layer(down ? layers - 1 - p : p);
                    };
                    const auto held = [&](const VecD &x, size_t p) {
                        return VecD(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(layer_at(p).frame()->end));
                    };
                    const auto act = [&](VecD &x, size_t p, bool undo) {
                        const auto end = static_cast<std::ptrdiff_t>(layer_at(p).frame()->end);
                        const double factor = std::ldexp(1.0, static_cast<int>(layer_at(p).core().gate_index) + 1);
                        std::rotate(x.begin(), x.begin() + (undo ? end - 1 : 1), x.begin() + end);
                        std::for_each(x.begin(), x.begin() + end, [&](double &v) {
                            v *= undo ? 1.0 / factor : factor;
                        });
                    };

                    frames::SweepState sweep;
                    VecD op = op_in;
                    sweep.begin(frames::FrameSweep(view, down), op, op_in, true);
                    std::vector<VecD> op_after(layers);
                    for (size_t p = 0; p < layers; ++p) {
                        static_cast<void>(sweep.cross(op, p));
                        act(op, p, false);
                        op_after[p] = held(op, p);
                    }
                    static_cast<void>(sweep.cross(op, layers));

                    std::vector<VecD> state_before(layers);
                    static_cast<void>(frames::sweep(state_values, view, !down, [&](VecD &x, size_t j) {
                        const size_t p = layers - 1 - j;
                        state_before[p] = held(x, p);
                        act(x, p, false);
                    }));

                    VecD state;
                    state_in.scatter_into(state);
                    sweep.begin_reverse(state, state_in);
                    for (size_t p = layers; p-- > 0;) {
                        sweep.cross_reverse(op, state, layers - 1 - p);
                        BOOST_TEST_CONTEXT("undoing step " << p) {
                            BOOST_TEST(held(op, p) == op_after[p], boost::test_tools::per_element());
                            BOOST_TEST(held(state, p) == state_before[p], boost::test_tools::per_element());
                        }
                        act(op, p, true);
                        act(state, p, false);
                    }
                }
            }
        }
    }
}

BOOST_AUTO_TEST_SUITE_END()
