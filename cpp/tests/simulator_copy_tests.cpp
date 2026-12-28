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
#include <type_traits>
#include <vector>

#include "PropagatorTestAccess.h"
#include "TestUtilities.h"
#include "monoprop/MonomialPropagator.h"
#include "monoprop/detail/mpi/MPICompat.h"

// Copy-constructing a simulator must produce a fully independent deep copy -- the mechanism behind
// Python __deepcopy__. The operator store is non-copyable, so the copy rebuilds it via clone() and
// find()/indexing() have to work on the copy's own rows. The MPI communicator handle is shared.

using namespace test_utils;
using namespace monoprop;

// Copy assignment is deliberately deleted: the unique_ptr-owned store needs no assignment.
static_assert(std::is_copy_constructible_v<MonomialPropagator<8>>, "simulator must be copyable");
static_assert(std::is_move_constructible_v<MonomialPropagator<8>>, "simulator must stay movable");
static_assert(!std::is_copy_assignable_v<MonomialPropagator<8>>, "copy assignment stays deleted");

BOOST_FIXTURE_TEST_CASE(copy_constructed_simulator_matches_energy, ExampleDataFix) {
    SimulatorConfig cfg{.comm = MPI_COMM_SELF};
    auto sim = build_simulator<n_modes>(data, cfg);
    sim.build_graph(data.majoranas, data.param_inds, data.gen_coeffs);

    auto copy = sim;

    BOOST_TEST(copy.graph_layers() == sim.graph_layers());
    BOOST_TEST(copy.size() == sim.size());

    const double e_orig = sim.expectation_value_functional()(data.parameters);
    const double e_copy = copy.expectation_value_functional()(data.parameters);
    BOOST_CHECK_SMALL(e_orig - e_copy, 1e-13);
}

BOOST_FIXTURE_TEST_CASE(copy_is_independent_of_source, ExampleDataFix) {
    SimulatorConfig cfg{.comm = MPI_COMM_SELF};
    auto sim = build_simulator<n_modes>(data, cfg);

    auto copy = sim;
    BOOST_TEST(copy.graph_layers() == 0u);

    sim.build_graph(data.majoranas, data.param_inds, data.gen_coeffs);
    BOOST_TEST(sim.graph_layers() > 0u);
    BOOST_TEST(copy.graph_layers() == 0u);

    copy.build_graph(data.majoranas, data.param_inds, data.gen_coeffs);
    const double e_sim = sim.expectation_value_functional()(data.parameters);
    const double e_copy = copy.expectation_value_functional()(data.parameters);
    BOOST_CHECK_SMALL(e_sim - e_copy, 1e-13);
}

// The layer list is per-instance (vector<Layer>); the immutable LayerCores are shared via shared_ptr.
// Contracting one copy in place truncates only its own layer list, and destroying it only drops its
// core references.
BOOST_FIXTURE_TEST_CASE(copy_graph_survives_other_being_contracted_and_destroyed, ExampleDataFix) {
    SimulatorConfig cfg{.comm = MPI_COMM_SELF};
    auto original = build_simulator<n_modes>(data, cfg);
    original.build_graph(data.majoranas, data.param_inds, data.gen_coeffs);

    const size_t layers_before = original.graph_layers();
    BOOST_TEST(layers_before > 0u);
    const double e_before = original.expectation_value_functional()(data.parameters);

    {
        auto copy = original;
        BOOST_TEST(copy.graph_layers() == layers_before);

        copy.contract_partially(data.parameters, /*inplace=*/true);
        BOOST_TEST(copy.graph_layers() < layers_before);
        BOOST_TEST(original.graph_layers() == layers_before);
    }

    BOOST_TEST(original.graph_layers() == layers_before);
    const double e_after = original.expectation_value_functional()(data.parameters);
    BOOST_CHECK_SMALL(e_before - e_after, 1e-13);
}

BOOST_FIXTURE_TEST_CASE(copy_constructed_simulator_index_valid, ExampleDataFix) {
    SimulatorConfig cfg{.comm = MPI_COMM_SELF};
    auto sim = build_simulator<n_modes>(data, cfg);
    sim.build_graph(data.majoranas, data.param_inds, data.gen_coeffs);

    auto copy = sim;

    const auto &idx = copy.indexing();
    BOOST_TEST(idx.size() == sim.indexing().size());
    bool all_found = true;
    idx.for_each([&](const auto &mono, size_t i) {
        const auto f = idx.find(mono);
        if (!f || *f != i) {
            all_found = false;
        }
    });
    BOOST_TEST(all_found);
}

// The parameter index lives on each propagator's own layers, so relabelling a copy, also after extending it, neither
// copies the shared cores nor changes the source. The build_graph_* prefix also runs this case in the T = 4 launch.
BOOST_FIXTURE_TEST_CASE(build_graph_relabel_keeps_layer_cores_shared, ExampleDataFix) {
    SimulatorConfig cfg{.comm = MPI_COMM_SELF};
    auto source = build_simulator<n_modes>(data, cfg);
    source.build_graph(data.majoranas, data.param_inds, data.gen_coeffs);
    const size_t layers = source.graph_layers();
    BOOST_REQUIRE(layers > 0U);
    const auto mapping = source.parameter_mapping();

    using Access = monoprop::detail::PropagatorTestAccess<n_modes>;
    const auto shares_cores = [&](const auto &copy) {
        const auto &ours = Access::shards(source);
        const auto &theirs = Access::shards(copy);
        for (size_t shard = 0; shard < ours.size(); ++shard) {
            for (size_t layer = 0; layer < layers; ++layer) {
                if (ours[shard]->graph.get_layer(layer).shared_core()
                    != theirs[shard]->graph.get_layer(layer).shared_core()) {
                    return false;
                }
            }
        }
        return true;
    };
    // The rotation a Heisenberg extension applies: the newest parameters move to the front.
    const auto rotated = [](VecZ indices, size_t shift) {
        const size_t count = *std::ranges::max_element(indices) + 1;
        std::ranges::for_each(indices, [&](size_t &index) { index = (index + shift) % count; });
        return indices;
    };

    auto copy = source;
    copy.set_parameter_mapping(rotated(mapping, 1));
    BOOST_TEST(copy.parameter_mapping() == rotated(mapping, 1), boost::test_tools::per_element());
    BOOST_TEST(source.parameter_mapping() == mapping, boost::test_tools::per_element());
    BOOST_TEST(shares_cores(copy));

    auto extended = source;
    extended.build_graph({data.majoranas.front()}, {data.parameters.size()}, {data.gen_coeffs.front()});
    extended.set_parameter_mapping(rotated(extended.parameter_mapping(), 1));
    BOOST_TEST(extended.graph_layers() == layers + 1);
    BOOST_TEST(source.parameter_mapping() == mapping, boost::test_tools::per_element());
    BOOST_TEST(shares_cores(extended));

    // The new gate at angle zero, in front, leaves the source's energy.
    VecD parameters{0.0};
    parameters.insert(parameters.end(), data.parameters.begin(), data.parameters.end());
    BOOST_CHECK_SMALL(extended.expectation_value(parameters) - source.expectation_value(data.parameters), 1e-12);
}
