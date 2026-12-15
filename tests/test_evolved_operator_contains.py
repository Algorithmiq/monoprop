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

"""Coverage for ``evolved_operator_contains``, the membership companion to ``evolved_operator``.

Oracle throughout: the key set of ``evolved_operator(atol=0.0)``, which enumerates every stored
term, zeros included. Every propagator here runs serially; the MPI behaviour is covered in
``test_monoprop_mpi.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from monoprop import (
    Circuit,
    ExpGate,
    MajoranaPropagator,
    PauliPropagator,
)
from monoprop.majorana import Majorana
from monoprop.pauli import Pauli, PauliOperator
from tests.absent_terms import absent_majorana_term
from tests.reference_data import load_problem

if TYPE_CHECKING:
    from collections.abc import Container, Mapping

    from tests.reference_data import FermionicProblem

DATA = Path(__file__).parent / "data"

N_QUBITS = 6


@pytest.fixture(scope="module")
def problem() -> FermionicProblem:
    """The Majorana case the tests below share; they read it and never mutate it."""
    return load_problem(DATA / "random_exact.msgpack")


def _majorana(
    problem: FermionicProblem, schrodinger_cutoff: int | None = None
) -> MajoranaPropagator:
    prop = MajoranaPropagator(
        problem.operator,
        problem.monomial_circuit.initial_state,
        cutoff=2 * problem.n_modes,
        schrodinger_cutoff=schrodinger_cutoff,
    )
    prop.build_graph(problem.monomial_circuit.to_circuit())
    return prop


def _evolved_terms(
    prop: MajoranaPropagator | PauliPropagator, parameters: np.ndarray | None = None
) -> Mapping[Any, complex]:
    """The oracle: every term ``evolved_operator`` returns at ``atol=0.0``, zeros included."""
    if parameters is None:
        parameters = np.linspace(0.1, 0.9, prop.n_parameters)
    return prop.evolved_operator(parameters, atol=0.0).terms


def _pauli(schrodinger_cutoff: int | None = None) -> PauliPropagator:
    prop = PauliPropagator(
        PauliOperator({Pauli("ZZ", (0, 1)): 1.0, Pauli("XY", (2, 3)): 0.5}, N_QUBITS),
        initial_state=[],
        cutoff=N_QUBITS,
        schrodinger_cutoff=schrodinger_cutoff,
    )
    circuit = Circuit(
        tuple(
            ExpGate(PauliOperator({Pauli(letters, qubits): 1.0}, N_QUBITS))
            for letters, qubits in (
                ("XX", (0, 1)),
                ("YZ", (1, 2)),
                ("ZX", (2, 3)),
                ("XY", (3, 4)),
                ("YY", (4, 5)),
            )
        ),
        N_QUBITS,
    )
    prop.build_graph(circuit)
    return prop


def _absent_term(prop: MajoranaPropagator, n_modes: int) -> tuple[int, ...]:
    """A Majorana term the evolved operator does not carry; asserted found, not trusted."""
    return absent_majorana_term(_evolved_terms(prop), n_modes)


def _absent_pauli(carried: Container[Pauli]) -> Pauli:
    """A single-qubit Pauli the evolved operator does not carry; asserted found, not trusted."""
    candidates = (
        Pauli(letter, (qubit,)) for qubit in range(N_QUBITS) for letter in "XYZ"
    )
    absent = next((term for term in candidates if term not in carried), None)
    if absent is None:
        pytest.fail("no absent single-qubit Pauli to probe")
    return absent


@pytest.mark.parametrize("schrodinger", [False, True])
def test_every_evolved_term_is_contained(
    problem: FermionicProblem, *, schrodinger: bool
) -> None:
    """Every term ``evolved_operator(atol=0.0)`` returns is contained, in both pictures."""
    prop = _majorana(problem, 2 * problem.n_modes if schrodinger else None)

    terms = list(_evolved_terms(prop))
    assert len(terms) > 1

    contained = prop.evolved_operator_contains(terms)

    assert contained.dtype == bool
    assert contained.shape == (len(terms),)
    assert contained.all()


@pytest.mark.parametrize("schrodinger", [False, True])
def test_pauli_terms_are_contained(*, schrodinger: bool) -> None:
    """The Pauli front-end answers for its own terms, carried and absent."""
    prop = _pauli(schrodinger_cutoff=4 if schrodinger else None)
    terms = list(_evolved_terms(prop))
    absent = _absent_pauli(terms)

    contained = prop.evolved_operator_contains([*terms, absent])

    assert contained[:-1].all()
    assert not contained[-1]


@pytest.mark.parametrize("schrodinger", [False, True])
def test_pauli_identity_is_contained(*, schrodinger: bool) -> None:
    """The Pauli identity is carried in both pictures.

    It is the core term in the Heisenberg picture and a stored term of the state in the
    Schrodinger picture.
    """
    prop = _pauli(schrodinger_cutoff=4 if schrodinger else None)
    identity = Pauli("", ())

    assert identity in _evolved_terms(prop)
    np.testing.assert_array_equal(prop.evolved_operator_contains([identity]), [True])


def test_pauli_query_order_and_repeats_are_preserved() -> None:
    """``out[i]`` belongs to ``terms[i]`` for Pauli terms too, repeats included."""
    prop = _pauli()
    terms = list(_evolved_terms(prop))
    absent = _absent_pauli(terms)

    contained = prop.evolved_operator_contains(
        [absent, terms[0], absent, terms[-1], terms[0]]
    )

    np.testing.assert_array_equal(contained, [False, True, False, True, True])


def test_pauli_out_of_range_term_raises() -> None:
    """A Pauli on a qubit outside the system is rejected, not looked up."""
    with pytest.raises(RuntimeError, match="out of range"):
        _pauli().evolved_operator_contains([Pauli("X", (N_QUBITS,))])


def test_pauli_front_end_rejects_a_raw_slot_tuple() -> None:
    """Symplectic slots are an engine-internal encoding, so the Pauli front-end takes Pauli only."""
    with pytest.raises(TypeError, match="Pauli objects"):
        _pauli().evolved_operator_contains([(0, 1)])


def test_carried_term_with_a_zero_coefficient_is_contained(
    problem: FermionicProblem,
) -> None:
    """The case the query exists for: a coefficient of zero does not make a term absent.

    At zero angles every amplitude a gate generates in the Schrodinger state is ``sin(0) = 0``, yet
    the term is stored, so the coefficient reads 0 for it exactly as for an absent term.
    """
    prop = _majorana(problem, schrodinger_cutoff=4)
    zeros = np.zeros(prop.n_parameters)

    evolved = _evolved_terms(prop, zeros)
    zero = next(term for term, coeff in evolved.items() if coeff == 0)
    absent = _absent_term(prop, problem.n_modes)

    coefficients = prop.evolved_operator_coefficients([zero, absent], zeros)
    assert coefficients[0] == coefficients[1] == 0

    np.testing.assert_array_equal(
        prop.evolved_operator_contains([zero, absent]), [True, False]
    )


def test_absent_term_is_not_contained(problem: FermionicProblem) -> None:
    """A term the evolved operator does not carry is False, not a raise."""
    prop = _majorana(problem)

    contained = prop.evolved_operator_contains([_absent_term(prop, problem.n_modes)])

    np.testing.assert_array_equal(contained, [False])


def test_query_order_and_repeats_are_preserved(problem: FermionicProblem) -> None:
    """``out[i]`` belongs to ``terms[i]``; a repeated term is answered once per occurrence."""
    prop = _majorana(problem)
    terms = list(_evolved_terms(prop))
    absent = _absent_term(prop, problem.n_modes)

    contained = prop.evolved_operator_contains(
        [absent, terms[0], absent, terms[-1], terms[0]]
    )

    np.testing.assert_array_equal(contained, [False, True, False, True, True])


def test_majorana_objects_and_raw_tuples_agree(problem: FermionicProblem) -> None:
    """A Majorana term object is looked up as its raw index tuple is."""
    prop = _majorana(problem)
    terms = [*list(_evolved_terms(prop))[:4], _absent_term(prop, problem.n_modes)]

    np.testing.assert_array_equal(
        prop.evolved_operator_contains(terms),
        prop.evolved_operator_contains([Majorana(*term) for term in terms]),
    )


def test_heisenberg_identity_is_the_core_term(problem: FermionicProblem) -> None:
    """In the Heisenberg picture the empty term is the core term, always carried.

    ``evolved_operator(atol=0.0)`` re-adds it whatever its value, so it is contained even when the
    initial operator has no identity term.
    """
    assert () not in problem.operator.terms
    prop = _majorana(problem)

    assert () in _evolved_terms(prop)
    np.testing.assert_array_equal(prop.evolved_operator_contains([()]), [True])


def test_schrodinger_identity_is_an_ordinary_term(problem: FermionicProblem) -> None:
    """In the Schrodinger picture the identity is a term of the state, answered like any other.

    The initial state's identity amplitude is stored as an ordinary term, so the enumeration
    returns it and the query must find it.
    """
    prop = _majorana(problem, schrodinger_cutoff=2 * problem.n_modes)

    assert () in _evolved_terms(prop)
    np.testing.assert_array_equal(prop.evolved_operator_contains([()]), [True])


def test_empty_query_returns_an_empty_array(problem: FermionicProblem) -> None:
    """An empty query is an empty answer."""
    contained = _majorana(problem).evolved_operator_contains([])

    assert contained.shape == (0,)
    assert contained.dtype == bool


def test_out_of_range_term_raises(problem: FermionicProblem) -> None:
    """The engine encodes with the checked path, so a term outside the system is rejected."""
    with pytest.raises(RuntimeError, match="out of range"):
        _majorana(problem).evolved_operator_contains([(2 * problem.n_modes,)])


def test_non_canonical_term_is_rejected(problem: FermionicProblem) -> None:
    """``(14, 0)`` would resolve to the row of ``(0, 14)``; the front-end refuses it instead."""
    with pytest.raises(ValueError, match="Majorana indices must be"):
        _majorana(problem).evolved_operator_contains([(14, 0)])
