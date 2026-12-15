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

// Test-only support shared by the evolved_operator_coefficients() and evolved_operator_contains() suites.

#include <complex>
#include <optional>
#include <utility>
#include <vector>

#include "TestUtilities.h"
#include "monoprop/MonomialPropagator.h"
#include "monoprop/detail/mpi/MPICompat.h"

namespace test_utils {

/// A serial Majorana propagator over `data` whose graph is built and ready to contract. In the Schrodinger picture
/// (`schrodinger_cutoff`) the state's identity amplitude is an ordinary index row, so the empty key resolves through
/// the store rather than through core_term().
template <size_t NumModes>
auto built_sim(const CaseData &data, unsigned int cutoff, std::optional<unsigned int> schrodinger_cutoff = std::nullopt)
    -> MonomialPropagator<NumModes> {
    auto sim = MonomialPropagator<NumModes>(data.hamiltonian,
                                            cutoff,
                                            data.initial_state,
                                            schrodinger_cutoff,
                                            MPI_COMM_SELF,
                                            std::nullopt,
                                            std::nullopt,
                                            CutoffType::Length,
                                            std::nullopt,
                                            NumModes,
                                            Basis::Majorana);
    sim.build_graph(data.majoranas, data.param_inds, data.gen_coeffs);
    return sim;
}

/// The keys of `terms`, as evolved_operator_terms() returns them, in the same order.
inline auto keys_of(const std::vector<std::pair<VecZ, std::complex<double>>> &terms) -> std::vector<VecZ> {
    std::vector<VecZ> keys;
    keys.reserve(terms.size());
    for (const auto &[indices, coeff] : terms) {
        keys.push_back(indices);
    }
    return keys;
}

} // namespace test_utils
