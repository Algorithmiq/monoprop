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
// load_coefficients() replaces the evolved coefficients with a vector in contract_partially()'s layout. Every case runs
// at the launch's T; cpp/tests/CMakeLists.txt also reruns the suite at T = 4, where the layout spans several shards.

#include <boost/test/unit_test.hpp>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

#include "PropagatorTestAccess.h"
#include "TestUtilities.h"
#include "monoprop/MonomialPropagator.h"
#include "monoprop/detail/mpi/MPICompat.h"

namespace {

using namespace monoprop;
using namespace test_utils;

constexpr size_t kNumModes = 8;
constexpr unsigned int kCutoff = 8;
using Access = monoprop::detail::PropagatorTestAccess<kNumModes>;

auto make_sim(const CaseData &data, std::optional<unsigned int> schrodinger_cutoff) -> MonomialPropagator<kNumModes> {
    return MonomialPropagator<kNumModes>(data.hamiltonian,
                                         kCutoff,
                                         data.initial_state,
                                         schrodinger_cutoff,
                                         MPI_COMM_SELF,
                                         std::nullopt,
                                         std::nullopt,
                                         CutoffType::Length,
                                         std::nullopt,
                                         kNumModes,
                                         Basis::Majorana);
}

auto built_sim(const CaseData &data, std::optional<unsigned int> schrodinger_cutoff) -> MonomialPropagator<kNumModes> {
    auto sim = make_sim(data, schrodinger_cutoff);
    sim.build_graph(data.majoranas, data.param_inds, data.gen_coeffs);
    return sim;
}

const std::vector<std::optional<unsigned int>> kPictures{std::nullopt, kCutoff};

} // namespace

// Loading the contracted coefficients and forgetting the graph gives the replayed energy; the source is untouched.
BOOST_AUTO_TEST_CASE(load_coefficients_round_trip_forgets_graph) {
    const auto data = load_case_data<kNumModes>("random_exact.msgpack");
    for (const auto &sch : kPictures) {
        BOOST_TEST_CONTEXT("schrodinger=" << sch.has_value()) {
            auto sim = built_sim(data, sch);
            const double energy = sim.expectation_value(data.parameters);
            const auto contracted = sim.contract_partially(data.parameters, false);

            MonomialPropagator<kNumModes> copy(sim);
            copy.load_coefficients(contracted, true);
            BOOST_TEST(copy.graph_layers() == 0U);
            BOOST_TEST(copy.expectation_value({}) == energy, boost::test_tools::tolerance(1e-10));
            BOOST_TEST(sim.expectation_value(data.parameters) == energy);
            BOOST_TEST(sim.graph_layers() == data.majoranas.size());
        }
    }
}

// Keeping the graph replays it on top of the loaded values: the current picture reloads to the same energy, and a
// scaled picture scales the energy without its core term.
BOOST_AUTO_TEST_CASE(load_coefficients_keeps_graph_and_replays_on_top) {
    const auto data = load_case_data<kNumModes>("random_exact.msgpack");
    for (const auto &sch : kPictures) {
        BOOST_TEST_CONTEXT("schrodinger=" << sch.has_value()) {
            auto sim = built_sim(data, sch);
            const double energy = sim.expectation_value(data.parameters);
            // Zero angles replay as the identity, so this is the current picture.
            const auto picture = sim.contract_partially(VecD(data.parameters.size(), 0.0), false);

            MonomialPropagator<kNumModes> same(sim);
            same.load_coefficients(picture, false);
            BOOST_TEST(same.graph_layers() == sim.graph_layers());
            BOOST_TEST(same.expectation_value(data.parameters) == energy);

            VecD doubled = picture;
            for (auto &value : doubled) {
                value *= 2.0;
            }
            MonomialPropagator<kNumModes> scaled(sim);
            scaled.load_coefficients(doubled, false);
            const double core = sim.core_term();
            BOOST_TEST(scaled.expectation_value(data.parameters) - core == 2.0 * (energy - core),
                       boost::test_tools::tolerance(1e-10));
        }
    }
}

// A wrong length is refused before anything changes; earlier functionals reject later calls; the routing report is
// marked done.
BOOST_AUTO_TEST_CASE(load_coefficients_validation_and_side_effects) {
    const auto data = load_case_data<kNumModes>("random_exact.msgpack");
    for (const auto &sch : kPictures) {
        BOOST_TEST_CONTEXT("schrodinger=" << sch.has_value()) {
            auto fresh = make_sim(data, sch);
            BOOST_TEST(!Access::routing_coverage_reported(fresh));
            const auto initial = fresh.contract_partially({}, false);
            BOOST_REQUIRE(initial.size() == fresh.size());
            fresh.load_coefficients(initial, false);
            BOOST_TEST(Access::routing_coverage_reported(fresh));

            auto sim = built_sim(data, sch);
            const double energy = sim.expectation_value(data.parameters);
            const auto contracted = sim.contract_partially(data.parameters, false);
            VecD longer = contracted;
            longer.push_back(0.0);
            BOOST_CHECK_THROW(sim.load_coefficients(longer, true), std::invalid_argument);
            BOOST_CHECK_THROW(sim.load_coefficients(VecD(contracted.size() - 1, 0.0), true), std::invalid_argument);
            BOOST_TEST(!Access::is_invalid(sim));
            BOOST_TEST(sim.expectation_value(data.parameters) == energy);

            const auto functional = sim.expectation_value_functional();
            sim.load_coefficients(contracted, false);
            BOOST_CHECK_THROW(functional(data.parameters), std::runtime_error);
        }
    }
}
