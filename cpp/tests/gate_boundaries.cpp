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

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iterator>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "ShardedTestSupport.h"
#include "monoprop/Evolution.h"
#include "monoprop/MPFunctions.h"
#include "monoprop/MonomialPropagator.h"
#include "monoprop/detail/evolution/CosineRecompute.h"
#include "monoprop/detail/mpi/MPICompat.h"

using namespace monoprop;

namespace {

constexpr size_t kModes = 2;

auto make_sim() -> MonomialPropagator<kModes> {
    OperatorDict ham;
    ham[VecZ{0, 1}] = std::complex<double>{0.0, 1.0};
    VecZ initial_state{0, 1};
    return MonomialPropagator<kModes>(ham,
                                      2 * kModes,
                                      initial_state,
                                      std::nullopt,
                                      MPI_COMM_SELF,
                                      std::nullopt,
                                      std::nullopt,
                                      CutoffType::Length,
                                      std::nullopt);
}

} // namespace

BOOST_AUTO_TEST_CASE(n_gates_defaults_to_one_per_generator) {
    auto sim = make_sim();
    const std::vector<VecZ> monos{{0}, {1}, {2}};
    sim.build_graph(monos, VecZ{0, 1, 2}, VecD{1.0, 1.0, 1.0});
    BOOST_TEST(sim.graph_layers() == 3u);
    BOOST_TEST(sim.n_gates() == sim.graph_layers());
}

BOOST_AUTO_TEST_CASE(gate_indices_group_layers) {
    auto sim = make_sim();
    const std::vector<VecZ> monos{{0}, {1}, {2}};
    // Two monomials belong to gate 0, one to gate 1.
    sim.build_graph(monos, VecZ{0, 1, 2}, VecD{1.0, 1.0, 1.0}, VecZ{0, 0, 1});
    BOOST_TEST(sim.graph_layers() == 3u);
    BOOST_TEST(sim.n_gates() == 2u);
}

BOOST_AUTO_TEST_CASE(set_parameter_mapping_per_gate_ties_layers) {
    auto sim = make_sim();
    const std::vector<VecZ> monos{{0}, {1}, {2}};
    sim.build_graph(monos, VecZ{0, 1, 2}, VecD{1.0, 1.0, 1.0}, VecZ{0, 0, 1});

    // Length n_gates (2) selects the per-gate branch; both gates tied to one angle.
    sim.set_parameter_mapping(VecZ{0, 0});
    auto per_layer = sim.parameter_mapping();
    BOOST_TEST(per_layer.size() == 3u);
    BOOST_TEST(std::ranges::all_of(per_layer, [](size_t p) { return p == 0; }));

    // Distinct angles: gate 0's two layers share one param, gate 1's layer gets the other -- counted
    // rather than compared positionally, so the check holds regardless of layer ordering.
    sim.set_parameter_mapping(VecZ{0, 1});
    per_layer = sim.parameter_mapping();
    const auto zeros = std::ranges::count(per_layer, 0u);
    const auto ones = std::ranges::count(per_layer, 1u);
    BOOST_TEST(zeros == 2);
    BOOST_TEST(ones == 1);
}

BOOST_AUTO_TEST_CASE(set_parameter_mapping_per_layer_still_works) {
    auto sim = make_sim();
    const std::vector<VecZ> monos{{0}, {1}, {2}};
    sim.build_graph(monos, VecZ{0, 1, 2}, VecD{1.0, 1.0, 1.0}, VecZ{0, 0, 1});

    // Length graph_layers() -> per-layer branch.
    sim.set_parameter_mapping(VecZ{0, 0, 0});
    BOOST_TEST(sim.parameter_mapping().size() == 3u);
    BOOST_TEST(std::ranges::all_of(sim.parameter_mapping(), [](size_t p) { return p == 0; }));
}

// relabel copies each LayerCore, whose lazily-built derivative exchange layout is eval-time cache, not
// data: a mapping set after a gradient must behave exactly like one set before it.
BOOST_AUTO_TEST_CASE(set_parameter_mapping_after_gradient_matches_before) {
    const std::vector<VecZ> monos{{0}, {1}, {2}};
    const VecD params{0.3, 0.4};

    auto before = make_sim();
    before.build_graph(monos, VecZ{0, 1, 2}, VecD{1.0, 1.0, 1.0}, VecZ{0, 0, 1});
    before.set_parameter_mapping(VecZ{0, 1});
    const auto [value_before, grad_before] = before.expectation_value_and_gradient(params);

    auto after = make_sim();
    after.build_graph(monos, VecZ{0, 1, 2}, VecD{1.0, 1.0, 1.0}, VecZ{0, 0, 1});
    // Materialize the derivative layout first, then relabel: the copied cores must not inherit it.
    static_cast<void>(after.expectation_value_and_gradient(VecD{0.1, 0.2, 0.5}));
    after.set_parameter_mapping(VecZ{0, 1});
    const auto [value_after, grad_after] = after.expectation_value_and_gradient(params);

    BOOST_TEST(value_after == value_before, boost::test_tools::tolerance(1e-12));
    BOOST_REQUIRE_EQUAL(grad_after.size(), grad_before.size());
    for (size_t i = 0; i < grad_before.size(); ++i) {
        BOOST_TEST(grad_after[i] == grad_before[i], boost::test_tools::tolerance(1e-12));
    }
}

BOOST_AUTO_TEST_CASE(set_parameter_mapping_rejects_bad_length) {
    auto sim = make_sim();
    const std::vector<VecZ> monos{{0}, {1}, {2}};
    sim.build_graph(monos, VecZ{0, 1, 2}, VecD{1.0, 1.0, 1.0}, VecZ{0, 0, 1});
    // Length 4 matches neither graph_layers (3) nor n_gates (2).
    BOOST_CHECK_THROW(sim.set_parameter_mapping(VecZ{0, 1, 2, 3}), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(n_gates_accumulates_across_builds) {
    auto sim = make_sim();
    sim.build_graph(std::vector<VecZ>{{0}}, VecZ{0}, VecD{1.0});
    BOOST_TEST(sim.n_gates() == 1u);
    // Second call's local gate indices (iota) are offset by the existing gate count.
    sim.build_graph(std::vector<VecZ>{{1}}, VecZ{0}, VecD{1.0});
    BOOST_TEST(sim.n_gates() == 2u);
}

BOOST_AUTO_TEST_CASE(build_graph_rejects_malformed_gate_indices) {
    auto sim = make_sim();
    const std::vector<VecZ> monos{{0}, {1}};
    // A jump from 0 to 2 is not a contiguous run.
    BOOST_CHECK_THROW(sim.build_graph(monos, VecZ{0, 1}, VecD{1.0, 1.0}, VecZ{0, 2}), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(coeff_informed_build_graph_rejects_too_few_parameters) {
    auto sim = make_sim();
    sim.build_graph(std::vector<VecZ>{{0}, {1}}, VecZ{0, 1}, VecD{1.0, 1.0});

    // A coefficient-informed second build must supply enough parameters to replay that graph
    // (>= 2). Its own mapping references only parameter 0, so a length-1 vector passes the
    // per-mapping length check but is too short to contract the existing graph -- the guard
    // rejects it up front rather than seeding from a silently truncated prefix.
    BOOST_CHECK_THROW(
        sim.build_graph(std::vector<VecZ>{{2}}, VecZ{0}, VecD{1.0}, std::nullopt, std::optional<VecD>{VecD{0.5}}),
        std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(contract_partially_replays_existing_graph_and_supports_inplace) {
    auto sim = make_sim();
    sim.build_graph(std::vector<VecZ>{{0}, {1}}, VecZ{0, 1}, VecD{1.0, 1.0});
    BOOST_TEST(sim.graph_layers() == 2u);

    // Coefficient-informed extend on a non-empty graph: build_graph internally calls
    // contract_partially(existing_params, /*inplace=*/false) to reseed atol truncation. The new layer's
    // own parameter index (2) must be >= the existing graph's max index (1), so `parameters` here can
    // simultaneously satisfy this call's own length check (against its local mapping, {2}) and be long
    // enough to replay the existing graph (which needs 2 values).
    sim.build_graph(std::vector<VecZ>{{0}},
                    VecZ{2},
                    VecD{1.0},
                    std::nullopt,
                    std::optional<VecD>{VecD{0.5, 0.25, 0.1}});
    BOOST_TEST(sim.graph_layers() == 3u);

    // inplace=false: returns coefficients, leaves the graph intact.
    const auto peeked = sim.contract_partially(VecD{0.5, 0.25, 0.1}, false);
    BOOST_TEST(!peeked.empty());
    BOOST_TEST(sim.graph_layers() == 3u);

    // inplace=true: consumes the (entire) graph into the operator.
    const auto consumed = sim.contract_partially(VecD{0.5, 0.25, 0.1}, true);
    BOOST_TEST(consumed.size() == peeked.size());
    BOOST_TEST(sim.graph_layers() == 0u);
}

namespace {

constexpr size_t kBlockModes = 3;

// Every unpaired observable term is within cutoff 2, the regime where blockwise truncation is the
// literal Eq. 4 rule. `shards` is the root's thread budget T, captured at construction.
auto make_block_sim(unsigned int cutoff,
                    size_t shards = 1,
                    std::optional<unsigned int> schrodinger_cutoff = std::nullopt,
                    std::optional<size_t> max_sins = std::nullopt) -> MonomialPropagator<kBlockModes> {
    const sharded_test::ScopedEnv budget("monoprop_NUM_THREADS", std::to_string(shards));
    OperatorDict ham;
    ham[VecZ{0, 1}] = std::complex<double>{0.0, 0.7};
    ham[VecZ{2, 3}] = std::complex<double>{0.0, -0.4};
    ham[VecZ{0, 2}] = std::complex<double>{0.0, 0.3};
    ham[VecZ{1, 4}] = std::complex<double>{0.0, 0.5};
    MonomialPropagator<kBlockModes> sim(ham,
                                        cutoff,
                                        VecZ{0},
                                        schrodinger_cutoff,
                                        MPI_COMM_SELF,
                                        std::nullopt,
                                        std::nullopt,
                                        CutoffType::Length,
                                        std::nullopt,
                                        kBlockModes,
                                        Basis::Majorana,
                                        max_sins);
    if (shards > 1) {
        // Several shards: no single store represents the rank.
        BOOST_CHECK_THROW((void)sim.mp_op(), MultiShardUnsupported);
    }
    return sim;
}

// Two-term "excitation-like" gates and one four-index gate, each gate its own parameter.
const std::vector<VecZ> kBlockMonos{{0, 3}, {1, 2}, {2, 5}, {3, 4}, {0, 1, 2, 5}, {1, 4}, {0, 5}};
const VecZ kBlockMapping{0, 0, 1, 1, 2, 3, 3};
const VecD kBlockCoeffs{0.9, -0.9, 0.6, -0.6, 0.4, 1.1, -1.1};
const VecD kBlockParams{0.37, 1.21, -0.83, 2.4};
const VecZ kGateBlocks{0, 0, 1, 1, 2, 3, 3};

// Heisenberg, and Schrödinger over the full initial paired basis.
const std::array<std::optional<unsigned int>, 2> kPictures{std::nullopt, 2 * kBlockModes};

} // namespace

BOOST_AUTO_TEST_CASE(build_graph_rejects_malformed_block_ids) {
    auto sim = make_block_sim(2);
    BOOST_CHECK_THROW(
        sim.build_graph(kBlockMonos, kBlockMapping, kBlockCoeffs, std::nullopt, std::nullopt, std::nullopt, VecZ{0, 2}),
        std::runtime_error);
    BOOST_CHECK_THROW(sim.build_graph(kBlockMonos,
                                      kBlockMapping,
                                      kBlockCoeffs,
                                      std::nullopt,
                                      std::nullopt,
                                      std::nullopt,
                                      VecZ{0, 0, 1, 1, 2, 3, 2}),
                      std::runtime_error);
    BOOST_TEST(sim.graph_layers() == 0u);
}

// Invariant A: a block per monomial is standard truncation, bit for bit, with nothing retired.
BOOST_AUTO_TEST_CASE(one_block_per_monomial_is_standard_truncation) {
    for (const auto schrodinger_cutoff : kPictures) {
        BOOST_TEST_CONTEXT("schrodinger_cutoff " << schrodinger_cutoff.value_or(0)) {
            auto standard = make_block_sim(2, 1, schrodinger_cutoff);
            standard.build_graph(kBlockMonos, kBlockMapping, kBlockCoeffs);
            auto per_layer = make_block_sim(2, 1, schrodinger_cutoff);
            VecZ ids(kBlockMonos.size());
            std::iota(ids.begin(), ids.end(), size_t{0});
            per_layer
                .build_graph(kBlockMonos, kBlockMapping, kBlockCoeffs, std::nullopt, std::nullopt, std::nullopt, ids);
            BOOST_TEST(per_layer.size() == standard.size());
            BOOST_TEST(per_layer.operator_memory_usage().retired_rows == 0u);
            BOOST_TEST(per_layer.expectation_value(kBlockParams) == standard.expectation_value(kBlockParams));
        }
    }
}

// Invariant B: one block over the whole circuit cuts only at the end, where it drops only unpaired
// terms over the cutoff. Neither picture reads those here -- the reference state scores paired terms
// only, and every unpaired observable term is within the cutoff -- so it is exact (the untruncated
// Heisenberg cutoff 2 * modes).
BOOST_AUTO_TEST_CASE(one_block_over_everything_is_exact) {
    auto exact = make_block_sim(2 * kBlockModes);
    exact.build_graph(kBlockMonos, kBlockMapping, kBlockCoeffs);
    for (const auto schrodinger_cutoff : kPictures) {
        BOOST_TEST_CONTEXT("schrodinger_cutoff " << schrodinger_cutoff.value_or(0)) {
            auto blocked = make_block_sim(2, 1, schrodinger_cutoff);
            blocked.build_graph(kBlockMonos,
                                kBlockMapping,
                                kBlockCoeffs,
                                std::nullopt,
                                std::nullopt,
                                std::nullopt,
                                VecZ(kBlockMonos.size(), 0));
            BOOST_TEST(blocked.operator_memory_usage().retired_rows > 0u);
            BOOST_TEST(blocked.expectation_value(kBlockParams) == exact.expectation_value(kBlockParams),
                       boost::test_tools::tolerance(1e-12));
        }
    }
}

// Retirement is shard-local; the shard count must not change the result.
BOOST_AUTO_TEST_CASE(blockwise_truncation_is_shard_count_invariant) {
    const auto run = [](size_t shards, bool seeded, std::optional<unsigned int> schrodinger_cutoff) {
        auto sim = make_block_sim(2, shards, schrodinger_cutoff);
        sim.build_graph(kBlockMonos,
                        kBlockMapping,
                        kBlockCoeffs,
                        std::nullopt,
                        seeded ? std::optional<VecD>{kBlockParams} : std::nullopt,
                        std::nullopt,
                        kGateBlocks);
        return sim.expectation_value_and_gradient(kBlockParams);
    };
    for (const auto schrodinger_cutoff : kPictures) {
        for (const bool seeded : {false, true}) {
            BOOST_TEST_CONTEXT("schrodinger_cutoff " << schrodinger_cutoff.value_or(0) << ", seeded " << seeded) {
                const auto [e1, g1] = run(1, seeded, schrodinger_cutoff);
                const auto [e3, g3] = run(3, seeded, schrodinger_cutoff);
                BOOST_TEST(e1 == e3, boost::test_tools::tolerance(1e-12));
                BOOST_TEST_REQUIRE(g1.size() == g3.size());
                for (size_t i = 0; i < g1.size(); ++i) {
                    BOOST_TEST(g1[i] == g3[i], boost::test_tools::tolerance(1e-12));
                }
            }
        }
    }
}

namespace {

// The gates twice, one block per pass: a single block over them retires rows (one_block_over_everything_is_exact).
auto two_pass_circuit() -> std::tuple<std::vector<VecZ>, VecZ, VecD, VecZ, VecD> {
    std::vector<VecZ> monos = kBlockMonos;
    monos.insert(monos.end(), kBlockMonos.begin(), kBlockMonos.end());
    VecZ mapping = kBlockMapping;
    VecD coeffs = kBlockCoeffs;
    VecZ blocks(kBlockMonos.size(), 0);
    VecD params = kBlockParams;
    for (size_t i = 0; i < kBlockMonos.size(); ++i) {
        mapping.push_back(kBlockMapping[i] + kBlockParams.size());
        coeffs.push_back(kBlockCoeffs[i]);
        blocks.push_back(1);
    }
    for (const double p : kBlockParams) {
        params.push_back(0.5 * p);
    }
    return {monos, mapping, coeffs, blocks, params};
}

} // namespace

/*
 * A block end removes the rows it retires and moves the block's other rows down over them, so the store holds live rows
 * only. Each block's layers keep the numbering they were built in (their RowFrame), the frames tile the rows after the
 * observable's, and a compacted frame's layers carry the cosine part over their own rows, which no later block reads.
 */
BOOST_AUTO_TEST_CASE(blockwise_truncation_compacts_retired_rows) {
    const auto [monos, mapping, coeffs, blocks, params] = two_pass_circuit();
    for (const auto schrodinger_cutoff : kPictures) {
        BOOST_TEST_CONTEXT("schrodinger_cutoff " << schrodinger_cutoff.value_or(0)) {
            auto sim = make_block_sim(2, 1, schrodinger_cutoff);
            const size_t rows_before = sim.mp_op().size();
            sim.build_graph(monos, mapping, coeffs, std::nullopt, std::nullopt, std::nullopt, blocks);
            const auto &op = sim.mp_op();
            const auto &graph = sim.graph();
            BOOST_TEST_REQUIRE(op.retired_count() > 0u);
            BOOST_TEST(op.compacted());
            BOOST_TEST(sim.operator_memory_usage().retired_rows == op.retired_count());

            std::vector<const RowFrame *> frames;
            const size_t layers = graph.layers();
            for (size_t k = 0; k < layers; ++k) {
                const auto &layer = graph.get_layer(graph.newest_first() ? layers - 1 - k : k);
                const RowFrame *frame = layer.frame();
                BOOST_TEST_REQUIRE(frame != nullptr);
                if (frames.empty() || frames.back() != frame) {
                    frames.push_back(frame);
                }
                // Each layer reads rows of its own numbering: below its frame's end.
                const auto lt = layer.traversal();
                BOOST_TEST(lt.scaled_count() <= frame->end);
                std::vector<TermIndex> cos;
                detail::cos_indices_mask(detail::full_cos_mask<kBlockModes>(op.inverted_index(), lt, Basis::Majorana),
                                         cos);
                BOOST_TEST(std::ranges::all_of(cos, [&](size_t r) { return r < frame->end; }));
                BOOST_TEST((layer.own_cos() != nullptr) == frame->compacted);
                if (const CosMask *own = layer.own_cos()) {
                    std::vector<TermIndex> own_rows;
                    detail::cos_indices_mask(*own, own_rows);
                    BOOST_TEST(std::ranges::all_of(own_rows, [&](size_t r) {
                        return r >= frame->floor && r < lt.scaled_count();
                    }));
                }
            }
            BOOST_TEST_REQUIRE(frames.size() == 2u);
            BOOST_TEST(frames.front()->compacted);
            BOOST_TEST(frames.front()->floor == rows_before);
            BOOST_TEST(frames.back()->floor == frames.front()->kept_end());
            BOOST_TEST(frames.back()->kept_end() == op.size());
            size_t retired = 0;
            for (const RowFrame *frame : frames) {
                const bool ascending = std::ranges::adjacent_find(frame->survivors, std::ranges::greater_equal{})
                                       == frame->survivors.end();
                BOOST_TEST(ascending);
                for (const TermIndex r : frame->survivors) {
                    BOOST_TEST(r >= frame->floor);
                    BOOST_TEST(r < frame->end);
                }
                retired += frame->end - frame->kept_end();
            }
            BOOST_TEST(retired == op.retired_count());
            BOOST_TEST(sim.graph_memory_usage().row_frame_bytes > 0u);
        }
    }
}

// Replay across compacted frames, forward and back: the gradient matches central differences of the expectation value.
BOOST_AUTO_TEST_CASE(blockwise_gradient_matches_finite_differences) {
    const auto [monos, mapping, coeffs, blocks, params] = two_pass_circuit();
    for (const auto schrodinger_cutoff : kPictures) {
        for (const size_t shards : {size_t{1}, size_t{3}}) {
            BOOST_TEST_CONTEXT("schrodinger_cutoff " << schrodinger_cutoff.value_or(0) << ", shards " << shards) {
                auto sim = make_block_sim(2, shards, schrodinger_cutoff);
                sim.build_graph(monos, mapping, coeffs, std::nullopt, std::nullopt, std::nullopt, blocks);
                const auto [energy, grad] = sim.expectation_value_and_gradient(params);
                BOOST_TEST(energy == sim.expectation_value(params), boost::test_tools::tolerance(1e-13));
                BOOST_TEST_REQUIRE(grad.size() == params.size());
                constexpr double step = 1e-6;
                for (size_t i = 0; i < params.size(); ++i) {
                    VecD up = params;
                    VecD down = params;
                    up[i] += step;
                    down[i] -= step;
                    const double fd = (sim.expectation_value(up) - sim.expectation_value(down)) / (2 * step);
                    BOOST_TEST(std::abs(grad[i] - fd) < 1e-6);
                }
            }
        }
    }
}

/*
 * The same where the cosines nearly vanish: the reverse pass then cannot undo a layer from its output and needs the
 * recorded pre-layer values (record_pre_layer()). The energy uses no records, so its differences check them
 * independently. Which rows a record names across an edge is pre_layer_records_follow_the_rows_across_an_edge's part.
 */
BOOST_AUTO_TEST_CASE(blockwise_gradient_survives_vanishing_cosines) {
    const auto [monos, mapping, coeffs, blocks, angles] = two_pass_circuit();
    VecD signs;
    std::ranges::transform(coeffs, std::back_inserter(signs), [](double c) { return std::copysign(1.0, c); });
    for (const double cosine : {1e-3, 1e-7, 1e-10, 1e-13}) {
        // |cos(2 * param)| is about `cosine` or 0.3, in turn.
        VecD params(angles.size());
        for (size_t i = 0; i < params.size(); ++i) {
            params[i] = (std::numbers::pi / 4) - (0.5 * (i % 3 == 1 ? 0.3 : cosine));
        }
        for (const auto schrodinger_cutoff : kPictures) {
            for (const size_t shards : {size_t{1}, size_t{3}}) {
                BOOST_TEST_CONTEXT("cosine " << cosine << ", schrodinger_cutoff " << schrodinger_cutoff.value_or(0)
                                             << ", shards " << shards) {
                    auto sim = make_block_sim(2, shards, schrodinger_cutoff);
                    sim.build_graph(monos, mapping, signs, std::nullopt, std::nullopt, std::nullopt, blocks);
                    BOOST_TEST_REQUIRE(sim.operator_memory_usage().retired_rows > 0u);
                    const VecD grad = sim.expectation_value_and_gradient(params).second;
                    BOOST_TEST_REQUIRE(grad.size() == params.size());
                    constexpr double step = 1e-4;
                    for (size_t i = 0; i < params.size(); ++i) {
                        VecD up = params;
                        VecD down = params;
                        up[i] += step;
                        down[i] -= step;
                        const double fd = (sim.expectation_value(up) - sim.expectation_value(down)) / (2 * step);
                        BOOST_TEST(std::abs(grad[i] - fd) < 1e-6);
                    }
                }
            }
        }
    }
}

// A window that stops at the first block end evolves the rows that block kept exactly as a graph of that block alone,
// and hands back the later block's rows unchanged.
BOOST_AUTO_TEST_CASE(partial_replay_crosses_compacted_frames) {
    const std::vector<VecZ> early{{0, 3}, {0, 1, 2, 5}};
    const auto build = [](MonomialPropagator<kBlockModes> &sim, const std::vector<VecZ> &monos, const VecZ &blocks) {
        VecZ mapping(monos.size());
        std::iota(mapping.begin(), mapping.end(), size_t{0});
        sim.build_graph(monos, mapping, VecD(monos.size(), 1.0), std::nullopt, std::nullopt, std::nullopt, blocks);
    };
    const auto replay = [](MonomialPropagator<kBlockModes> &sim, size_t layers, VecD in) {
        const MPGraphView window = sim.graph().slice_view(layers);
        VecD angles(layers);
        std::ranges::generate(angles, [angle = 0.0]() mutable { return angle += 0.1; });
        const auto cos = detail::make_cos_callbacks<kBlockModes>(sim.mp_op().inverted_index(), window, Basis::Majorana);
        return evolve_operator(std::move(in), window, angles, MPI_COMM_SELF, cos.scale);
    };
    for (const auto schrodinger_cutoff : kPictures) {
        BOOST_TEST_CONTEXT("schrodinger_cutoff " << schrodinger_cutoff.value_or(0)) {
            auto both = make_block_sim(2, 1, schrodinger_cutoff);
            // Heisenberg processes the circuit's last block first, Schrödinger its first.
            const bool schrodinger = schrodinger_cutoff.has_value();
            std::vector<VecZ> monos = schrodinger ? early : kBlockMonos;
            VecZ blocks(monos.size(), 0);
            const auto &second = schrodinger ? kBlockMonos : early;
            monos.insert(monos.end(), second.begin(), second.end());
            blocks.resize(monos.size(), 1);
            build(both, monos, blocks);
            auto first = make_block_sim(2, 1, schrodinger_cutoff);
            build(first, early, VecZ(early.size(), 0));
            const size_t shared = first.mp_op().size();
            BOOST_TEST_REQUIRE(both.mp_op().size() > shared);
            BOOST_TEST_REQUIRE(first.mp_op().retired_count() > 0u);

            VecD in(both.mp_op().size());
            std::iota(in.begin(), in.end(), 1.0);
            const auto split = in.begin() + static_cast<std::ptrdiff_t>(shared);
            VecD expected = replay(first, early.size(), VecD(in.begin(), split));
            expected.insert(expected.end(), split, in.end());
            BOOST_TEST(replay(both, early.size(), in) == expected, boost::test_tools::per_element());
        }
    }
}

// ev() is linear in the operator, so its operator gradient, swept back across compacted frames, dotted with the
// operator gives ev() back.
BOOST_AUTO_TEST_CASE(operator_gradient_crosses_compacted_frames) {
    const auto [monos, mapping, coeffs, blocks, params] = two_pass_circuit();
    for (const auto schrodinger_cutoff : kPictures) {
        BOOST_TEST_CONTEXT("schrodinger_cutoff " << schrodinger_cutoff.value_or(0)) {
            auto sim = make_block_sim(2, 1, schrodinger_cutoff);
            sim.build_graph(monos, mapping, coeffs, std::nullopt, std::nullopt, std::nullopt, blocks);
            auto &op = sim.mp_op();
            BOOST_TEST_REQUIRE(op.compacted());
            const bool schrodinger = schrodinger_cutoff.has_value();
            // Schrödinger evolves the state, so there the two swap places.
            const VecD evolved = schrodinger ? VecD(op.dense_state()) : VecD(op.get_operator());
            const VecD partner = schrodinger ? VecD(op.get_operator()) : VecD(op.dense_state());
            const auto state = EvalState::dense(partner);
            const auto view = sim.graph().replay_view();
            const size_t layers = view.layers();
            VecZ one_each(layers);
            std::iota(one_each.begin(), one_each.end(), size_t{0});
            VecD angles(layers);
            std::ranges::generate(angles, [angle = 0.0]() mutable { return angle += 0.1; });
            const VecD unit(layers, 1.0);
            const auto cos = detail::make_cos_callbacks<kBlockModes>(op.inverted_index(), view, Basis::Majorana);
            const EvalRequest request{.e_core = 0.0,
                                      .state = state,
                                      .op = evolved,
                                      .parameter_mapping = one_each,
                                      .gen_coeffs = unit,
                                      .graph = view,
                                      .params = angles};
            const VecD gradient = ev_op_gradient(request, MPI_COMM_SELF, cos);
            BOOST_TEST_REQUIRE(gradient.size() == evolved.size());
            BOOST_TEST(inner_product(gradient, evolved) == ev(request, MPI_COMM_SELF, cos),
                       boost::test_tools::tolerance(1e-12));
        }
    }
}

// A seeded Schrödinger build scores new paired rows as it goes. A block end that removes scored rows moves the mark
// scoring resumes from, or the paired rows the next gates create are never scored. Without coefficient tolerances the
// seed decides nothing, so an unseeded build, which scores once at its end, is the reference.
BOOST_AUTO_TEST_CASE(seeded_build_scores_paired_rows_after_a_compaction) {
    const std::vector<VecZ> monos{{0, 1, 2, 4}, {0, 4}, {1, 2, 3, 5}};
    const VecD params{0.3, 0.5, 0.7};
    for (const size_t shards : {size_t{1}, size_t{3}}) {
        BOOST_TEST_CONTEXT("shards " << shards) {
            const auto energy = [&](const std::optional<VecD> &seed) {
                // The initial basis stops at one pair, so the last gate creates paired rows.
                auto sim = make_block_sim(2, shards, 2);
                sim.build_graph(monos, {0, 1, 2}, {1.0, 1.0, 1.0}, std::nullopt, seed, std::nullopt, VecZ{0, 0, 1});
                BOOST_TEST(sim.operator_memory_usage().retired_rows > 0u);
                return sim.expectation_value(params);
            };
            BOOST_TEST(energy(params) == energy(std::nullopt), boost::test_tools::tolerance(1e-12));
        }
    }
}

// Max-sins truncation. At the largest limit no partner is ever declined, so the graph and results are
// those of a propagator without one; the counts alone take memory.
BOOST_AUTO_TEST_CASE(max_sins_at_the_limit_matches_off) {
    for (const auto schrodinger_cutoff : kPictures) {
        BOOST_TEST_CONTEXT("schrodinger_cutoff " << schrodinger_cutoff.value_or(0)) {
            auto off = make_block_sim(2, 1, schrodinger_cutoff);
            off.build_graph(kBlockMonos, kBlockMapping, kBlockCoeffs);
            auto on = make_block_sim(2, 1, schrodinger_cutoff);
            on.update_max_sins(MonomialPropagator<kBlockModes>::kMaxSinsLimit);
            on.build_graph(kBlockMonos, kBlockMapping, kBlockCoeffs);
            BOOST_TEST(on.size() == off.size());
            BOOST_TEST(on.expectation_value(kBlockParams) == off.expectation_value(kBlockParams));
            BOOST_TEST(off.operator_memory_usage().sin_count_bytes == 0u);
            BOOST_TEST(on.operator_memory_usage().sin_count_bytes >= on.size());
        }
    }
}

// Uncounted sines (count_sins = false) never decline a partner, even at max_sins = 0.
BOOST_AUTO_TEST_CASE(max_sins_uncounted_call_matches_off) {
    auto off = make_block_sim(2);
    off.build_graph(kBlockMonos, kBlockMapping, kBlockCoeffs);
    auto uncounted = make_block_sim(2);
    uncounted.update_max_sins(0);
    uncounted.build_graph(kBlockMonos,
                          kBlockMapping,
                          kBlockCoeffs,
                          std::nullopt,
                          std::nullopt,
                          std::nullopt,
                          std::nullopt,
                          /*count_sins=*/false);
    BOOST_TEST(uncounted.size() == off.size());
    BOOST_TEST(uncounted.expectation_value(kBlockParams) == off.expectation_value(kBlockParams));
}

// Counts are shard-local and cross shards in the query records; the shard count must not change the
// result. The constructor argument reaches every shard.
BOOST_AUTO_TEST_CASE(max_sins_is_shard_count_invariant) {
    const auto run = [](size_t shards, std::optional<unsigned int> schrodinger_cutoff, bool blocks) {
        auto sim = make_block_sim(2, shards, schrodinger_cutoff, /*max_sins=*/1);
        BOOST_TEST(sim.max_sins().value_or(0) == 1u);
        sim.build_graph(kBlockMonos,
                        kBlockMapping,
                        kBlockCoeffs,
                        std::nullopt,
                        std::nullopt,
                        std::nullopt,
                        blocks ? std::optional<VecZ>{kGateBlocks} : std::nullopt);
        const auto [e, g] = sim.expectation_value_and_gradient(kBlockParams);
        return std::tuple{sim.size(), e, g};
    };
    for (const auto schrodinger_cutoff : kPictures) {
        for (const bool blocks : {false, true}) {
            BOOST_TEST_CONTEXT("schrodinger_cutoff " << schrodinger_cutoff.value_or(0) << ", blocks " << blocks) {
                const auto [n1, e1, g1] = run(1, schrodinger_cutoff, blocks);
                const auto [n3, e3, g3] = run(3, schrodinger_cutoff, blocks);
                BOOST_TEST(n1 == n3);
                BOOST_TEST(e1 == e3, boost::test_tools::tolerance(1e-12));
                BOOST_TEST_REQUIRE(g1.size() == g3.size());
                for (size_t i = 0; i < g1.size(); ++i) {
                    BOOST_TEST(g1[i] == g3[i], boost::test_tools::tolerance(1e-12));
                }
            }
        }
    }
}
