# Copyright 2026 Algorithmiq
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Loading coefficient vectors from Python (``MonomialPropagator.load_coefficients``)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from monoprop import Circuit, MajoranaPropagator
from tests.test_blockwise_truncation import (
    N_MODES,
    STATE,
    _random_commuting_gate,
    _random_hamiltonian,
)


def _built_propagator(schrodinger_cutoff: int | None):
    rng = np.random.default_rng(21)
    hamiltonian = _random_hamiltonian(rng, 2)
    gates = [_random_commuting_gate(rng) for _ in range(6)]
    theta = rng.uniform(0, 2 * np.pi, len(gates))
    mp = MajoranaPropagator(
        hamiltonian, STATE, cutoff=2, schrodinger_cutoff=schrodinger_cutoff
    )
    mp.build_graph(Circuit(gates, N_MODES, parameters=theta, initial_state=STATE))
    return mp, theta


@pytest.mark.parametrize(
    "schrodinger_cutoff", [None, 4], ids=["heisenberg", "schrodinger"]
)
def test_round_trip_from_a_list_forgets_graph(schrodinger_cutoff):
    mp, theta = _built_propagator(schrodinger_cutoff)
    energy = mp.expectation_value(theta)
    n_parameters = mp.n_parameters
    coeffs = mp.contract_partially(theta, inplace=False)
    loaded = copy.deepcopy(mp)
    loaded.load_coefficients(coeffs.tolist(), forget_graph=True)
    assert loaded.graph_layers == 0
    assert loaded.n_parameters == 0
    assert loaded.expectation_value([]) == pytest.approx(energy, rel=1e-10)
    assert mp.n_parameters == n_parameters


def test_strided_array_keeps_graph():
    mp, theta = _built_propagator(None)
    energy = mp.expectation_value(theta)
    n_parameters = mp.n_parameters
    picture = mp.contract_partially(np.zeros(len(theta)), inplace=False)
    strided = np.repeat(picture, 2)[::2]
    assert not strided.flags.c_contiguous
    mp.load_coefficients(strided)
    assert mp.n_parameters == n_parameters
    assert mp.expectation_value(theta) == pytest.approx(energy, rel=1e-10)


def test_wrong_length_raises_value_error():
    mp, theta = _built_propagator(None)
    energy = mp.expectation_value(theta)
    coeffs = mp.contract_partially(theta, inplace=False)
    with pytest.raises(ValueError, match="load_coefficients expects"):
        mp.load_coefficients(coeffs[:-1])
    assert mp.expectation_value(theta) == energy


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize(
    "schrodinger_cutoff", [None, 4], ids=["heisenberg", "schrodinger"]
)
def test_loaded_vector_reads_back_row_by_row(schrodinger_cutoff, threads, monkeypatch):
    monkeypatch.setenv("monoprop_NUM_THREADS", str(threads))
    mp, theta = _built_propagator(schrodinger_cutoff)
    values = np.arange(1.0, mp.size() + 1.0)
    mp.load_coefficients(values)
    kept = mp.contract_partially(np.zeros(len(theta)), inplace=False)
    np.testing.assert_array_equal(kept, values)
    mp.load_coefficients(values[::-1], forget_graph=True)
    dropped = mp.contract_partially([], inplace=False)
    np.testing.assert_array_equal(dropped, values[::-1])


@pytest.mark.parametrize("as_input", [np.asarray, list], ids=["array", "list"])
def test_complex_coefficients_raise_type_error(as_input):
    mp, theta = _built_propagator(None)
    energy = mp.expectation_value(theta)
    coeffs = mp.contract_partially(theta, inplace=False)
    with pytest.raises(TypeError, match="real coefficients"):
        mp.load_coefficients(as_input(1j * np.asarray(coeffs)))
    assert mp.expectation_value(theta) == energy
