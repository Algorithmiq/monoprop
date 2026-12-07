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
#include <complex>
#include <optional>
#include <set>
#include <vector>

#include "TestUtilities.h"
#include "monoprop/MonomialPropagator.h"
#include "monoprop/algebra/AlgebraCommon.h"
#include "monoprop/detail/mpi/MPICompat.h"

// evolved_operator_contains() looks caller-supplied keys up in the shards' operator indices without contracting.
// Oracle throughout: the key set of evolved_operator_terms(params, 0.0), which enumerates every stored row, zeros
// included. Every case runs at the launch's T; cpp/tests/CMakeLists.txt also reruns the suite at T = 2 and 4.

namespace {

using namespace monoprop;
using namespace test_utils;

constexpr size_t kNumModes = 8;
constexpr unsigned int kCutoff = 8;

auto built_sim(const CaseData &data, std::optional<unsigned int> schrodinger_cutoff = std::nullopt)
    -> MonomialPropagator<kNumModes> {
    auto sim = MonomialPropagator<kNumModes>(data.hamiltonian,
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
    sim.build_graph(data.majoranas, data.param_inds, data.gen_coeffs);
    return sim;
}

auto keys_of(const std::vector<std::pair<VecZ, std::complex<double>>> &terms) -> std::vector<VecZ> {
    std::vector<VecZ> keys;
    keys.reserve(terms.size());
    for (const auto &[indices, coeff] : terms) {
        keys.push_back(indices);
    }
    return keys;
}

// A weight-2 monomial the enumeration does not return; asserted found rather than trusted.
auto absent_pair(const std::vector<std::pair<VecZ, std::complex<double>>> &terms) -> VecZ {
    const auto keys = keys_of(terms);
    const std::set<VecZ> present(keys.begin(), keys.end());
    for (size_t i = 0; i < 2 * kNumModes; ++i) {
        for (size_t j = i + 1; j < 2 * kNumModes; ++j) {
            if (!present.contains(VecZ{i, j})) {
                return VecZ{i, j};
            }
        }
    }
    BOOST_FAIL("no absent weight-2 monomial to probe");
    return {};
}

auto all_true(const std::vector<bool> &flags) -> bool {
    return std::ranges::all_of(flags, [](bool flag) { return flag; });
}

} // namespace

// Every enumerated term is carried, and the enumeration covers every stored row, so the two agree on the whole key
// set in both pictures.
BOOST_AUTO_TEST_CASE(evolved_contains_every_enumerated_term) {
    const auto data = load_case_data<kNumModes>("random_exact.msgpack");
    for (const auto schrodinger_cutoff : {std::optional<unsigned int>{}, std::optional<unsigned int>{kCutoff}}) {
        BOOST_TEST_CONTEXT("schrodinger " << schrodinger_cutoff.has_value()) {
            auto sim = built_sim(data, schrodinger_cutoff);
            const auto terms = sim.evolved_operator_terms(data.parameters, 0.0);
            BOOST_REQUIRE(!terms.empty());
            BOOST_TEST(terms.size() == sim.size());

            const auto carried = sim.evolved_operator_contains(keys_of(terms));
            BOOST_REQUIRE_EQUAL(carried.size(), terms.size());
            BOOST_TEST(all_true(carried));
        }
    }
}

// The case the query exists for: a carried term whose coefficient is exactly zero. At zero angles every amplitude a
// gate generates in the Schrodinger state is sin(0) = 0, yet the row is stored, so the coefficient query reads 0 for
// it just as for an absent term, and only the membership query tells them apart.
BOOST_AUTO_TEST_CASE(evolved_contains_carried_term_with_zero_coefficient) {
    const auto data = load_case_data<kNumModes>("random_exact.msgpack");
    auto sim = built_sim(data, kCutoff);
    const VecD zeros(data.parameters.size(), 0.0);

    const auto terms = sim.evolved_operator_terms(zeros, 0.0);
    const auto zero = std::ranges::find_if(terms, [](const auto &term) { return term.second == 0.0; });
    BOOST_REQUIRE_MESSAGE(zero != terms.end(), "no carried term with a zero coefficient at zero angles");
    const auto absent = absent_pair(terms);

    const auto coeffs = sim.evolved_operator_coefficients(zeros, {zero->first, absent});
    BOOST_TEST(coeffs[0] == coeffs[1]);

    const auto carried = sim.evolved_operator_contains({zero->first, absent});
    BOOST_REQUIRE_EQUAL(carried.size(), 2u);
    BOOST_TEST(carried[0]);
    BOOST_TEST(!carried[1]);
}

// The answer is positional: out[q] belongs to keys[q], a repeated key is answered once per occurrence, and absent
// keys interleaved with carried ones stay false.
BOOST_AUTO_TEST_CASE(evolved_contains_answers_each_query_in_order) {
    const auto data = load_case_data<kNumModes>("random_exact.msgpack");
    auto sim = built_sim(data);
    const auto terms = sim.evolved_operator_terms(data.parameters, 0.0);
    BOOST_REQUIRE(terms.size() > 1);
    const auto absent = absent_pair(terms);

    const auto carried =
        sim.evolved_operator_contains({absent, terms.front().first, absent, terms.back().first, terms.front().first});
    BOOST_TEST((carried == std::vector<bool>{false, true, false, true, true}));
}

// In the Heisenberg picture the identity is the core term, never an index row; evolved_operator_terms() leaves it out
// and the binder re-adds it, so it is always carried, even with no identity in the initial operator. In the
// Schrodinger picture it is an ordinary row of the state, answered like any other.
BOOST_AUTO_TEST_CASE(evolved_contains_empty_term_per_picture) {
    const auto data = load_case_data<kNumModes>("random_exact.msgpack");
    BOOST_REQUIRE(!data.hamiltonian.contains(VecZ{}));

    auto heisenberg = built_sim(data);
    BOOST_TEST(heisenberg.evolved_operator_contains({VecZ{}}).at(0));

    auto schrodinger = built_sim(data, kCutoff);
    const auto terms = schrodinger.evolved_operator_terms(data.parameters, 0.0);
    const bool enumerated = std::ranges::any_of(terms, [](const auto &term) { return term.first.empty(); });
    BOOST_TEST(schrodinger.evolved_operator_contains({VecZ{}}).at(0) == enumerated);
}

// The keys are user input, so the checked encode is mandatory: an out-of-range slot throws rather than writing past
// the monomial.
BOOST_AUTO_TEST_CASE(evolved_contains_out_of_range_slot_index_throws) {
    const auto data = load_case_data<kNumModes>("random_exact.msgpack");
    auto sim = built_sim(data);

    BOOST_CHECK_THROW(sim.evolved_operator_contains({VecZ{2 * kNumModes}}), AlgebraIndexOutOfRange);
}

BOOST_AUTO_TEST_CASE(evolved_contains_empty_query_list_returns_empty) {
    const auto data = load_case_data<kNumModes>("random_exact.msgpack");
    auto sim = built_sim(data);

    BOOST_TEST(sim.evolved_operator_contains({}).empty());
}
