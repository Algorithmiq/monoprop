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

"""Read-only access to the stored terms of each internal store (``MonomialPropagator.stored_terms``)."""

from __future__ import annotations

import gc
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest

from monoprop import (
    Circuit,
    MajoranaOperator,
    MajoranaPropagator,
    PauliOperator,
    PauliPropagator,
)
from tests.test_blockwise_truncation import (
    N_MODES,
    STATE,
    _random_commuting_gate,
    _random_hamiltonian,
    _random_runs,
    _retired_rows,
)

if TYPE_CHECKING:
    from monoprop.monomial_propagator import StoredTermsView


def _built_propagator(seed: int, schrodinger_cutoff: int | None, *, blockwise=False):
    rng = np.random.default_rng(seed)
    hamiltonian = _random_hamiltonian(rng, 2)
    gates = [_random_commuting_gate(rng) for _ in range(8)]
    theta = rng.uniform(0, 2 * np.pi, len(gates))
    mp = MajoranaPropagator(
        hamiltonian, STATE, cutoff=2, schrodinger_cutoff=schrodinger_cutoff
    )
    circuit = Circuit(gates, N_MODES, parameters=theta, initial_state=STATE)
    blocks = _random_runs(rng, len(gates)) if blockwise else None
    mp.build_graph(circuit, truncation_blocks=blocks)
    return mp, theta


def _spilled(store: StoredTermsView) -> dict[int, np.ndarray]:
    offsets = store.spilled_offsets
    return {
        int(row): store.spilled_positions[start:stop]
        for row, start, stop in zip(
            store.spilled_rows, offsets[:-1], offsets[1:], strict=True
        )
    }


def _row_indices(store: StoredTermsView, row: int, width: int) -> tuple[int, ...]:
    positions = store.positions
    count = int(positions[row, 0])
    spilled = count == np.iinfo(positions.dtype).max
    bits = _spilled(store)[row] if spilled else positions[row, 1 : 1 + count]
    return tuple(sorted(width - 1 - int(bit) for bit in bits))


def _decoded_terms(mp, coeffs: np.ndarray) -> dict[tuple[int, ...], complex]:
    """Majorana terms of the stores' live rows, with the stored coefficients decoded as the engine does."""
    terms: dict[tuple[int, ...], complex] = {}
    offset = 0
    for store in mp.stored_terms():
        for row in range(store.positions.shape[0]):
            indices = _row_indices(store, row, mp.stored_position_width)
            weight = len(indices)
            phase = 1j ** (weight * (weight - 1) // 2 % 4)
            assert indices not in terms
            terms[indices] = complex(np.round(coeffs[offset + row] * phase, 12))
        offset += store.positions.shape[0]
    assert offset == len(coeffs) == mp.size()
    return terms


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize(
    ("seed", "schrodinger_cutoff", "blockwise"),
    [(11, None, False), (11, 4, False), (51, None, True)],
    ids=["heisenberg", "schrodinger", "blockwise"],
)
def test_stored_terms_reproduce_evolved_operator(
    seed, schrodinger_cutoff, blockwise, threads, monkeypatch
):
    monkeypatch.setenv("monoprop_NUM_THREADS", str(threads))
    mp, theta = _built_propagator(seed, schrodinger_cutoff, blockwise=blockwise)
    assert (_retired_rows(mp) > 0) == blockwise
    coeffs = mp.contract_partially(theta, inplace=False)
    expected = dict(mp.evolved_operator(theta, atol=0.0).terms)
    if schrodinger_cutoff is None:
        expected.pop((), None)  # the core term is not a row
    stores = mp.stored_terms()
    assert len(stores) == threads
    if blockwise:  # the compaction that removed the retired rows also kept several spilled rows of one store
        assert max(len(store.spilled_rows) for store in stores) > 1
    assert _decoded_terms(mp, coeffs) == expected


def test_bit_position_of_majorana_index(monkeypatch):
    monkeypatch.setenv("monoprop_NUM_THREADS", "1")
    num_modes = 4
    terms = {(0, 3): 1j, (2, 5, 6, 7): -1.0, (1,): 1.0}
    mp = MajoranaPropagator(MajoranaOperator(terms, num_modes), STATE, cutoff=4)
    width = mp.stored_position_width
    assert width >= 2 * num_modes
    (store,) = mp.stored_terms()
    rows = {_row_indices(store, i, width) for i in range(store.positions.shape[0])}
    assert rows == set(terms)


@pytest.mark.parametrize(
    "name", ["positions", "spilled_rows", "spilled_offsets", "spilled_positions"]
)
def test_arrays_are_read_only(name):
    mp, _ = _built_propagator(12, None)
    view = mp.stored_terms()[0]
    array = getattr(view, name)
    assert array.size > 0
    with pytest.raises(ValueError, match="read-only"):
        array[...] = 0
    with pytest.raises(AttributeError):
        setattr(view, name, array)


def test_positions_share_the_store_memory():
    mp, _ = _built_propagator(13, None)
    first = mp.stored_terms()[0].positions
    second = mp.stored_terms()[0].positions
    assert first.__array_interface__["data"][0] == second.__array_interface__["data"][0]
    assert not first.flags.owndata


def test_positions_outlive_the_propagator():
    mp, _ = _built_propagator(14, None)
    core = mp._simulator._core
    references = sys.getrefcount(core)
    positions = mp.stored_terms()[0].positions
    assert positions.size > 0
    assert sys.getrefcount(core) == references + 1  # the array owns one
    snapshot = positions.copy()
    del mp, core
    gc.collect()
    np.testing.assert_array_equal(positions, snapshot)


@pytest.mark.parametrize("threads", [1, 4])
def test_wide_row_is_listed_as_spilled(threads, monkeypatch):
    monkeypatch.setenv("monoprop_NUM_THREADS", str(threads))
    num_modes = 8
    wide = tuple(range(14))
    terms = {wide: 1j, (0, 1): 1j}
    mp = MajoranaPropagator(MajoranaOperator(terms, num_modes), STATE, cutoff=4)
    (store,) = [s for s in mp.stored_terms() if len(s.spilled_rows)]
    positions = store.positions
    marker = np.iinfo(positions.dtype).max
    spilled_rows = [i for i in range(positions.shape[0]) if positions[i, 0] == marker]
    assert list(store.spilled_rows) == spilled_rows
    assert len(spilled_rows) == 1
    assert list(store.spilled_offsets) == [0, len(wide)]
    assert store.spilled_positions.dtype == positions.dtype
    bits = _spilled(store)[spilled_rows[0]]
    assert list(bits) == sorted(bits)
    assert tuple(sorted(mp.stored_position_width - 1 - int(b) for b in bits)) == wide


def test_pauli_slot_bit_position(monkeypatch):
    monkeypatch.setenv("monoprop_NUM_THREADS", "1")
    hamiltonian = PauliOperator({"ZZII": 0.7, "IXXI": -0.4, "IIYY": 0.3}, num_qubits=4)
    mp = PauliPropagator(hamiltonian, (0, 2), cutoff=4)
    (store,) = mp.stored_terms()
    slots = {
        _row_indices(store, row, mp.stored_position_width)
        for row in range(store.positions.shape[0])
    }
    raw = mp._simulator.evolved_operator([], 0.0)
    assert slots == set(raw) - {()}


def test_empty_stores_have_no_rows(monkeypatch):
    monkeypatch.setenv("monoprop_NUM_THREADS", "4")
    mp = MajoranaPropagator(MajoranaOperator({(0, 1): 1j}, 4), STATE, cutoff=4)
    stores = mp.stored_terms()
    assert sorted(store.positions.shape[0] for store in stores) == [0, 0, 0, 1]
    assert len({store.positions.shape[1] for store in stores}) == 1
    for store in stores:
        assert store.spilled_rows.size == store.spilled_positions.size == 0
        assert store.spilled_offsets.tolist() == [0]
