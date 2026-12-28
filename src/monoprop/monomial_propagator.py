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

"""Monomial propagator base class.

Shared engine for [MajoranaPropagator][monoprop.majorana_propagator.MajoranaPropagator] and
[PauliPropagator][monoprop.pauli_propagator.PauliPropagator], which pick the Majorana or Pauli
behavior of one compiled C++ engine through a runtime basis.

Gate information (the monomial generators, their coefficients, and the parameter each drives)
is owned by the propagation graph, so evaluation methods take only ``parameters``.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

import numpy as np

from monoprop._dispatch import dispatch

from .circuit import (
    Circuit,
    ExpGate,
    expand_monomials,
    validate_parameter_mapping,
)
from .majorana import MajoranaOperator
from .pauli import PauliOperator
from .utils import validate_basis_change

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Sequence
    from typing import Literal, Self

    from mpi4py import MPI

    from .majorana import Majorana
    from .pauli import Pauli

    ParameterValues = Circuit | Sequence[float] | np.ndarray | None
    # build_graph's blockwise truncation: None, "gate", or one hashable block label per gate.
    TruncationBlocks = Literal["gate"] | Sequence[Hashable] | None
    # A single operator term: a Pauli, a Majorana, or the raw index sequence either engine keys its terms by.
    OperatorTerm = Majorana | Pauli | Sequence[int] | np.ndarray

logger = logging.getLogger(__name__)


class StoredTermsView(Protocol):
    """Read-only view of the terms one internal store holds.

    [stored_terms][monoprop.monomial_propagator.MonomialPropagator.stored_terms] returns one per store and
    says what a row means and how long ``positions`` stays valid.
    """

    @property
    def positions(self) -> np.ndarray:
        """The rows, viewing the store's memory without a copy.

        Shape ``(n_rows, stride)`` and dtype ``uint8``, ``uint16`` or ``uint32``, by the stored width. In
        row ``i``, ``positions[i, 0]`` is the number of set bits ``c``, or the dtype's maximum for a spilled
        row (too wide to be stored inline); ``positions[i, 1:1 + c]`` are the set bit positions, ascending.
        Entries past them are unspecified.
        """

    @property
    def spilled_rows(self) -> np.ndarray:
        """The row indices of the spilled rows, ascending."""

    @property
    def spilled_offsets(self) -> np.ndarray:
        """``len(spilled_rows) + 1`` offsets into ``spilled_positions``."""

    @property
    def spilled_positions(self) -> np.ndarray:
        """The ascending set bit positions of every spilled row, concatenated.

        Row ``spilled_rows[k]`` holds ``spilled_positions[spilled_offsets[k]:spilled_offsets[k + 1]]``.
        """


T_op = TypeVar("T_op", MajoranaOperator, PauliOperator)


class MonomialPropagator(ABC, Generic[T_op]):
    """Abstract base for the classical monomial-propagation simulators.

    Subclasses implement ``__init__`` -- resolve their operator family to a
    [MajoranaOperator][monoprop.majorana.MajoranaOperator], then call ``_init_simulator`` -- and
    ``_circuit_gates``, which validates the circuit's gate family.

    Note:
        Heisenberg evolution consumes each [build_graph][] / [propagate][] call's gates
        back-to-front, so ``build_graph(a); build_graph(b)`` builds ``b + a``; Schrodinger
        (front-to-back) builds ``a + b``. [build_graph][] numbers the axis to match either way.

    Note:
        A propagator reads its thread count once, when it is constructed: ``monoprop_NUM_THREADS``,
        or the OpenMP default when that is unset. It is also the number of shards per MPI rank, and
        copies keep it; set it, with ``OMP_NUM_THREADS`` and ``OMP_DYNAMIC=FALSE``, before the
        process starts. The constructors take no thread, shard or partition argument. Energies and
        gradients are global, while [size][], [evolved_operator][] and [contract_partially][]
        describe this rank's terms only. See the parallelism guide for the launch contract.
    """

    _comm: MPI.Comm | None
    _n_params: int
    _system_size: int
    _initial_state: list[int]
    _simulator: object

    def _init_simulator(
        self,
        majorana_operator: MajoranaOperator,
        initial_state: Sequence[int] | np.ndarray,
        *,
        cutoff: int,
        schrodinger_cutoff: int | None,
        cutoff_type: str,
        lower_atol: float | None,
        upper_atol: float | None,
        max_sins: int | None,
        basis_change: list[list[int]] | None,
        comm: MPI.Comm | None,
        basis: str = "majorana",
    ) -> None:
        """Dispatch to the compiled per-mode simulator and record shared state.

        Args:
            majorana_operator: The observable; its ``num_modes`` sizes the simulator.
            initial_state: Reference state, as occupied mode/qubit indices.
            cutoff: Truncation parameter, read according to ``cutoff_type``.
            schrodinger_cutoff: State-truncation limit selecting Schrodinger; ``None`` = Heisenberg.
            cutoff_type: ``"length"`` or ``"support"``.
            lower_atol: Coefficient-truncation threshold, or ``None``.
            upper_atol: Coefficient-retention threshold, or ``None``.
            max_sins: Sine-count truncation limit for [build_graph][], or ``None``.
            basis_change: Internal per-Majorana basis change (``2 * num_modes`` entries).
            comm: Optional MPI communicator (must outlive the propagator). Pass a duplicate
                reserved for monoprop, such as ``MPI.COMM_WORLD.Dup()``: monoprop exchanges
                point-to-point messages on fixed tags, which your own sends and receives on the
                same communicator, including ``MPI.ANY_TAG`` receives, could match.
            basis: Engine basis -- ``"majorana"`` (default) or ``"pauli"``.
        """
        num_modes = majorana_operator.num_modes
        logger.debug(
            "_init_simulator. num_modes=%d, cutoff=%d, schrodinger_cutoff=%s",
            num_modes,
            cutoff,
            schrodinger_cutoff,
        )
        validate_basis_change(basis_change, num_modes)

        self._comm = comm
        self._n_params = 0
        self._system_size = num_modes
        self._initial_state = list(initial_state)
        # dispatch() returns the concrete adapter class for this mode count;
        # call it with keyword args matching the public constructor.
        self._simulator = dispatch(num_modes, comm)(  # type: ignore[call-arg]
            initial_operator=majorana_operator.terms,
            cutoff=cutoff,
            initial_state=list(initial_state),
            schrodinger_cutoff=schrodinger_cutoff,
            lower_atol=lower_atol,
            upper_atol=upper_atol,
            max_sins=max_sins,
            cutoff_type=cutoff_type,
            basis_change=basis_change,
            comm=comm,
            basis=basis,
        )

    @classmethod
    def from_circuit(
        cls,
        circuit: Circuit,
        initial_operator: object,
        **config: object,
    ) -> Self:
        """Construct a propagator from a circuit and propagate it in one step.

        The circuit supplies both the gates and the initial state; ``**config`` is forwarded to the
        constructor (``cutoff``, etc.).

        Returns:
            A propagator with ``circuit`` already evolved via [propagate][] and **no** graph
            stored; use [build_graph][] instead when a reusable graph is wanted.
        """
        propagator = cls(initial_operator, list(circuit.initial_state), **config)  # type: ignore[arg-type]
        propagator.propagate(circuit)
        return propagator

    @abstractmethod
    def _circuit_gates(self, circuit: Circuit) -> Sequence[ExpGate]:
        """Validate the circuit's gate family and return its gates for expansion."""
        raise NotImplementedError

    def _check_initial_state(self, circuit: Circuit) -> None:
        """Reject a circuit whose reference state disagrees with the propagator's.

        An *unspecified* circuit state (``None``) defers to the propagator's, while ``()`` is the
        vacuum, not "unspecified". Occupied-index sets compare order-insensitively.
        """
        if circuit._state_given and sorted(circuit.initial_state) != sorted(
            self._initial_state
        ):
            raise ValueError(
                f"circuit.initial_state {list(circuit.initial_state)} does not match the "
                f"propagator's initial state {list(self._initial_state)}. Construct the "
                "propagator with this circuit's initial state (or via from_circuit)."
            )

    def _check_circuit_width(self, circuit: Circuit) -> None:
        """Reject a circuit with a system width that disagrees with the propagator."""
        if circuit.system_size != self._system_size:
            raise ValueError(
                f"Circuit system_size={circuit.system_size} does not match propagator width "
                f"{self._system_size}."
            )

    def _validate_only_rotate_len_k(self, only_rotate_len_k: int | None) -> None:
        """Validate ``only_rotate_len_k``.

        Must be positive, and at most ``2 * num_qubits`` when the propagator knows its qubit count
        (i.e. on a [PauliPropagator][monoprop.pauli_propagator.PauliPropagator]).

        Args:
            only_rotate_len_k: Optional length cutoff for gate application.

        Returns:
            The validated optional cutoff.
        """
        if (
            only_rotate_len_k is not None
            and not 0 < only_rotate_len_k <= 2 * self._system_size
        ):
            raise ValueError(
                f"only_rotate_len_k={only_rotate_len_k} is out of range; must be 0 < k <= 2*num_qubits "
            )

    def _gate_block_ids(
        self, circuit: Circuit, truncation_blocks: TruncationBlocks
    ) -> list[int] | None:
        """Canonical per-gate block ids (contiguous runs numbered from 0), or ``None``.

        Raises:
            ValueError: If the labels do not match ``circuit.gates`` one to one, or a label
                recurs after a different one.
        """
        if truncation_blocks is None:
            return None
        n_gates = len(circuit.gates)
        if isinstance(truncation_blocks, str):
            if truncation_blocks != "gate":
                raise ValueError(
                    f'truncation_blocks must be None, "gate" or one label per gate; got '
                    f"{truncation_blocks!r}."
                )
            return list(range(n_gates))
        labels = list(truncation_blocks)
        if len(labels) != n_gates:
            raise ValueError(
                f"truncation_blocks has {len(labels)} labels but the circuit has {n_gates} "
                "gates (identity gates are dropped when the circuit is built; label "
                "circuit.gates)."
            )
        ids: list[int] = []
        closed: set[Hashable] = set()
        for position, label in enumerate(labels):
            if position > 0 and label == labels[position - 1]:
                ids.append(ids[-1])
                continue
            if label in closed:
                raise ValueError(
                    f"truncation_blocks label {label!r} recurs at gate {position} after a "
                    "different label; each block must be one contiguous run of gates."
                )
            if position > 0:
                closed.add(labels[position - 1])
            ids.append(len(closed))
        return ids

    def build_graph(
        self,
        circuit: Circuit,
        *,
        seed_parameters: ParameterValues = None,
        only_rotate_len_k: int | None = None,
        truncation_blocks: TruncationBlocks = None,
        count_sins: bool = True,
    ) -> None:
        """Append a circuit to the propagation graph.

        Builds (or extends) the reusable evolution graph, recording each layer's driving parameter
        and generator coefficient so later evaluation takes only ``parameters``. A circuit's angle
        indices are local (``0``-based) and join the accumulated axis in the order of the
        equivalent single circuit (see the class note), so an extension is numbered exactly like
        the matching one-call build. In Heisenberg that renumbers the existing layers, lifting
        their indices by ``circuit.n_parameters``; Schrodinger leaves them where they are.

        Args:
            circuit: Gates to append, as a [Circuit][monoprop.circuit.Circuit].
            seed_parameters: Full parameter vector for the whole accumulated graph, on the axis
                the graph has *after* this call; regenerates the coefficient seed (by contracting
                the existing graph) so truncation sees realistic coefficients. Needed only when
                extending a non-empty graph *with* coefficient-informed truncation. Defaults to
                the circuit's own parameters on the first call; omitted while extending, the new
                layers are built structurally. The engine validates the length of an explicit
                seed.
            only_rotate_len_k: If given, apply gates to monomials of length <= k even where they
                anticommute -- useful ahead of expectation-value estimation in the Schrodinger
                picture with many free-fermionic (length-2 Majorana) generators.
            truncation_blocks: Blockwise truncation. ``None`` (default) applies
                the structural cutoff after every generator term. ``"gate"`` makes each gate one
                block, so a multi-term gate is truncated once, independently of the order of its
                commuting terms. A sequence gives one block label per entry of ``circuit.gates``;
                each label must form one contiguous run of gates. Inside a block no structural
                cutoff applies; at the block's end every term the block created that is unpaired
                and over the cutoff is dropped, so
                [size][monoprop.monomial_propagator.MonomialPropagator.size] counts live terms
                only. See
                [Blockwise truncation](/features/cutoff#blockwise-truncation).
            count_sins: With ``max_sins`` set, ``False`` makes this call's sine branches free: a
                new term inherits its source's sine count, so the call creates every term
                standard truncation would. Use it for gates that should not spend the budget, such
                as candidate orbital rotations appended to a built graph. Ignored without
                ``max_sins``.

        Raises:
            ValueError: If ``truncation_blocks`` is malformed.
        """
        self._check_initial_state(circuit)
        self._check_circuit_width(circuit)
        self._validate_only_rotate_len_k(only_rotate_len_k)
        gate_blocks = self._gate_block_ids(circuit, truncation_blocks)

        num_new = circuit.n_parameters
        # Adjust seed order in heisenberg case
        rotate_axis = not self.schrodinger and self._n_params > 0 and num_new > 0

        if seed_parameters is not None:
            seed = seed_parameters
        elif self.graph_layers == 0:
            seed = circuit.parameters
        else:
            seed = None
        if rotate_axis and seed is not None:
            bound_seed = self._bind(seed)
            seed = bound_seed[num_new:] + bound_seed[:num_new]
        gates = self._circuit_gates(circuit)
        num_qubits = self._system_size
        mapping = [self._n_params + m for m in circuit.resolved_mapping]
        majoranas, gen_coeffs, per_monomial, gate_indices = expand_monomials(
            gates, mapping, num_qubits
        )
        # `seed` may be a NumPy array (an accepted ParameterValues type), so resolve to a list
        # first and treat an empty vector as "no seed" -- `if seed` would raise on an ndarray.
        bound = self._bind(seed) or None
        block_ids = (
            None if gate_blocks is None else [gate_blocks[g] for g in gate_indices]
        )
        self._simulator.build_graph(
            majoranas,
            per_monomial,
            gen_coeffs,
            gate_indices,
            bound,
            only_rotate_len_k,
            block_ids=block_ids,
            count_sins=bool(count_sins),
        )
        # Advance the axis only once the graph owns the layers: expand_monomials, _bind and the C++
        # validation all raise, and a retry after such a failure must reuse the same indices.
        self._n_params += circuit.n_parameters
        if rotate_axis:
            self._simulator.parameter_mapping = [
                (m + num_new) % self._n_params for m in self.parameter_mapping
            ]

    def propagate(
        self, circuit: Circuit, *, only_rotate_len_k: int | None = None
    ) -> None:
        """Evolve and contract immediately, without storing a graph.

        Retains no graph, so it is cheaper than [build_graph][] but is one-shot, at the
        circuit's own parameters.

        Args:
            circuit: Gates to apply, and the angle values to apply them at.
            only_rotate_len_k: See [build_graph][].
        """
        self._validate_only_rotate_len_k(only_rotate_len_k)
        self._check_initial_state(circuit)
        self._check_circuit_width(circuit)
        gates = self._circuit_gates(circuit)
        num_qubits = self._system_size
        majoranas, gen_coeffs, mapping, _gate_indices = expand_monomials(
            gates, circuit.resolved_mapping, num_qubits
        )
        self._simulator.propagate(
            majoranas,
            mapping,
            gen_coeffs,
            self._bind(circuit.parameters),
            only_rotate_len_k,
        )

    @property
    def n_parameters(self) -> int:
        """Size of the current graph's parameter axis.

        Follows the graph rather than accumulating: [build_graph][] extends it, a re-wire through
        [parameter_mapping][] resets it, and an in-place [contract_partially][] shrinks it to the
        axis of the layers that are left.
        """
        return self._n_params

    @property
    def n_gates(self) -> int:
        """Number of distinct authoring gates currently in the graph.

        A multi-term gate expands to several layers sharing one gate, so ``n_gates <= graph_layers``.
        """
        return self._simulator.n_gates()

    @property
    def parameter_mapping(self) -> list[int]:
        """The parameter mapping owned by the graph, one entry per graph layer.

        Entry ``i`` is the parameter index driving graph layer ``i`` (one generated monomial), in
        the same order as the parameter vector passed to [expectation_value][]. This is the graph's
        native per-monomial mapping, finer-grained than the per-gate mapping of the authoring
        [Circuit][monoprop.circuit.Circuit] when gates bundle several monomials.

        The layers run in the order of the equivalent single circuit (see [build_graph][]), which
        in Heisenberg puts the most recent extension first.
        """
        return list(self._simulator.parameter_mapping)

    @parameter_mapping.setter
    def parameter_mapping(self, mapping: Sequence[int]) -> None:
        """Re-wire which parameter drives each gate/layer, without rebuilding the graph.

        The mapping must be contiguous ``0..n-1``, and may be given per graph layer (length
        [graph_layers][], in parameter-vector order) or per gate (length [n_gates][],
        expanded so a multi-term gate's layers stay tied); when the two lengths coincide the
        per-layer reading wins. Functionals created earlier keep the mapping they were built with.
        """
        resolved = [int(m) for m in mapping]
        n_layers, n_gates = self.graph_layers, self.n_gates
        if len(resolved) == n_layers:
            validate_parameter_mapping(resolved, n_layers, "graph layers")
        elif len(resolved) == n_gates:
            validate_parameter_mapping(resolved, n_gates, "gates")
        else:
            raise ValueError(
                f"parameter_mapping has {len(resolved)} entries; expected {n_layers} "
                f"(per graph layer) or {n_gates} (per gate)."
            )
        self._simulator.parameter_mapping = resolved
        self._n_params = max(resolved, default=-1) + 1

    def expectation_value(
        self,
        parameters: ParameterValues = None,
    ) -> float:
        """Compute the expectation value at ``parameters``.

        Replays the stored graph against the current initial operator and reference state.

        Args:
            parameters: Variational parameter values, as a sequence in parameter-index order or a
                [Circuit][monoprop.circuit.Circuit] (whose parameters are used). ``None`` means an
                empty parameter vector.
        """
        return self._simulator.expectation_value(self._bind(parameters))

    def expectation_value_and_gradient(
        self,
        parameters: ParameterValues = None,
    ) -> tuple[float, np.ndarray]:
        """Compute the expectation value and gradient in a single backward pass over the graph.

        Args:
            parameters: Variational parameter values (see [expectation_value][]).

        Returns:
            ``(expectation_value, gradient)``, with ``gradient`` in parameter-axis order.
        """
        value, grad = self._simulator.expectation_value_and_gradient(
            self._bind(parameters)
        )
        return value, np.asarray(grad, dtype=np.float64)

    def gradient(
        self,
        parameters: ParameterValues = None,
    ) -> np.ndarray:
        """Compute the gradient at ``parameters``, as ``float64`` in parameter-axis order.

        Args:
            parameters: Variational parameter values (see [expectation_value][]).
        """
        return self.expectation_value_and_gradient(parameters)[1]

    def expectation_value_functional(
        self, pare_threshold: float | None = None
    ) -> Callable[..., float]:
        """Return a reusable callable computing the expectation value from parameters.

        The callable is built against the graph and initial-operator coefficients present now, so
        mutating either -- [build_graph][], [contract_partially][], [update_initial_operator][] --
        invalidates it; build a new one after such a call.

        Args:
            pare_threshold: Edge-retention cutoff for this functional's masked plan: edges
                contributing below it are pared away and skipped during replay, trading memory and
                accuracy for speed. ``None`` (default) disables paring.

        Returns:
            A callable ``fn(parameters=None) -> float``.

        Raises:
            RuntimeError: From the returned callable, if the propagator was mutated after this
                functional was created.
        """
        fn = self._simulator.expectation_value_functional(pare_threshold)
        return lambda parameters=None: fn(self._bind(parameters))

    def expectation_value_and_gradient_functional(
        self, pare_threshold: float | None = None
    ) -> Callable[..., tuple]:
        """Return a reusable callable computing (expectation value, gradient).

        Like [expectation_value_functional][], but one backward pass also yields the gradient. It is
        invalidated by the same mutations.

        Args:
            pare_threshold: See [expectation_value_functional][].

        Returns:
            A callable ``fn(parameters=None) -> (float, np.ndarray)``, gradient in parameter order.

        Raises:
            RuntimeError: From the returned callable, if the propagator was mutated after this
                functional was created.
        """
        fn = self._simulator.expectation_value_and_gradient_functional(pare_threshold)

        def _call(parameters=None):  # noqa: ANN001, ANN202
            value, grad = fn(self._bind(parameters))
            return value, np.asarray(grad, dtype=np.float64)

        return _call

    def expval(
        self,
        parameters: ParameterValues = None,
    ) -> float:
        """Shorthand for [expectation_value][].

        See [expectation_value][] for full documentation.
        """
        return self.expectation_value(parameters)

    def grad(
        self,
        parameters: ParameterValues = None,
    ) -> np.ndarray:
        """Shorthand for [gradient][].

        See [gradient][] for full documentation.
        """
        return self.gradient(parameters)

    def expval_and_grad(
        self,
        parameters: ParameterValues = None,
    ) -> tuple[float, np.ndarray]:
        """Shorthand for [expectation_value_and_gradient][].

        See [expectation_value_and_gradient][] for full documentation.
        """
        return self.expectation_value_and_gradient(parameters)

    def expval_functional(
        self, pare_threshold: float | None = None
    ) -> Callable[..., float]:
        """Shorthand for [expectation_value_functional][].

        See [expectation_value_functional][] for full documentation.
        """
        return self.expectation_value_functional(pare_threshold)

    def expval_and_grad_functional(
        self, pare_threshold: float | None = None
    ) -> Callable[..., tuple]:
        """Shorthand for [expectation_value_and_gradient_functional][].

        See [expectation_value_and_gradient_functional][] for full documentation.
        """
        return self.expectation_value_and_gradient_functional(pare_threshold)

    def contract_partially(
        self,
        parameters: ParameterValues = None,
        *,
        inplace: bool = True,
    ) -> np.ndarray:
        """Contract the graph into the operator/state at ``parameters``.

        Folds the stored gates, evaluated at ``parameters``, into the operand -- the initial operator
        in the Heisenberg picture, the reference state in the Schrodinger picture.

        Args:
            parameters: Variational parameter values (see [expectation_value][]).
            inplace: ``True`` (default) consumes the graph into the internal state, which also
                rewinds [n_parameters][] to the axis of the layers left behind -- a following
                [build_graph][] numbers its angles from there. ``False`` only returns the
                coefficients, leaving both the graph and the axis untouched.

        Returns:
            The evolved coefficients as a NumPy array, core term excluded -- of the state in the
            Schrodinger picture, of the operator in the Heisenberg picture. The array carries no term
            labels and covers this rank's terms only: each internal store's block (in the sharded
            OpenMP runtime, one shard per thread of the budget captured at construction),
            concatenated in store order. That order is stable
            for a fixed launch geometry -- the MPI rank count and ``monoprop_NUM_THREADS`` -- but
            positions are not comparable across geometries. Use [evolved_operator][] when you need
            coefficients tied to their terms.
        """
        coeffs = np.asarray(
            self._simulator.contract_partially(self._bind(parameters), inplace)
        )
        if inplace:
            # The contraction consumed the layers it folded, so the parameter axis has to follow the
            # graph that is left; otherwise the next build_graph() would append at a stale index.
            self._n_params = max(self._simulator.parameter_mapping, default=-1) + 1
        return coeffs

    def load_coefficients(
        self,
        coeffs: Sequence[float] | np.ndarray,
        *,
        forget_graph: bool = False,
    ) -> None:
        """Replace the evolved coefficients with ``coeffs``.

        The counterpart of [contract_partially][monoprop.monomial_propagator.MonomialPropagator.contract_partially]:
        ``coeffs`` has the layout it returns (this rank's store blocks in store order) and one entry per stored
        term ([size][monoprop.monomial_propagator.MonomialPropagator.size]). They replace the operator's
        coefficients in the Heisenberg picture and the state's in the Schrodinger picture; the core term is
        unchanged, and the identity's expectation value stays 1 in the Schrodinger picture whatever is loaded for
        its row. Every rank calls it with the same ``forget_graph``, each passing its own blocks. A wrong length
        raises on that rank only, while the other ranks have loaded theirs: agree across ranks that the call
        succeeded before the next collective one.
        Functionals created before the call reject later calls, and in the Heisenberg picture
        [term_expectation_values][monoprop.monomial_propagator.MonomialPropagator.term_expectation_values]
        raises afterwards.

        Args:
            coeffs: One coefficient per stored term, in contract_partially's layout.
            forget_graph: ``True`` drops the graph, as an in-place contraction does, and rewinds
                [n_parameters][monoprop.monomial_propagator.MonomialPropagator.n_parameters] to 0. ``False``
                keeps it, so it replays on top of the loaded values.

        Raises:
            TypeError: ``coeffs`` is complex; the stored coefficients are real.
            ValueError: ``coeffs`` does not have one entry per stored term.
        """
        if np.iscomplexobj(coeffs):
            raise TypeError("load_coefficients expects real coefficients, got complex.")
        self._simulator.load_coefficients(
            np.ascontiguousarray(coeffs, dtype=np.float64), forget_graph
        )
        if forget_graph:
            self._n_params = 0

    @property
    def stored_position_width(self) -> int:
        """Bit width of the bitsets [stored_terms][] positions refer to.

        Twice the compiled mode width, which can exceed ``2 * num_modes``.
        """
        return 2 * self._simulator.storage_num_modes

    def stored_terms(self) -> list[StoredTermsView]:
        """Return read-only access to the stored terms of each internal store.

        One entry per internal store of this rank (one per thread of the budget captured at
        construction), in the store order [contract_partially][] concatenates its blocks in. Row
        ``i`` of store ``s`` is the term whose coefficient is
        ``contract_partially(parameters, inplace=False)[offset_s + i]``, with ``offset_s`` the
        summed row counts of the earlier stores.

        A row is a bitset of width [stored_position_width][]. Majorana index ``j`` is bit
        ``stored_position_width - 1 - j`` (symplectic slot ``j`` in the Pauli basis), so ascending
        bit positions are descending indices.

        The coefficients are the stored ones: in the Majorana basis, the evolved-operator coefficient
        of a row of weight ``w`` is the stored value times ``1j ** (w * (w - 1) // 2 % 4)``.

        Warning:
            ``positions`` views the store's memory without a copy. Do not hold it across a call
            that changes the propagator: [build_graph][], [propagate][], an in-place
            [contract_partially][], [update_initial_operator][] or a truncation. The arrays keep
            the propagator alive, not the memory they view, which such a call may move or free.
            Take a copy of what must outlive it.

        Returns:
            One [StoredTermsView][monoprop.monomial_propagator.StoredTermsView] per internal store of this rank.
        """
        return self._simulator.stored_terms()

    @abstractmethod
    def evolved_operator(
        self,
        parameters: ParameterValues = None,
        *,
        atol: float = 1e-12,
    ) -> T_op:
        """Return the evolved operator/state without modifying simulator state.

        Equivalent to [contract_partially][] with ``inplace=False``, decoded into terms. Each
        concrete front-end implements this over its own operator type -- the engine yields raw index
        tuples (Majorana indices, or symplectic slots in the Pauli basis), which the subclass wraps
        into a [MajoranaOperator][monoprop.majorana.MajoranaOperator] or
        [PauliOperator][monoprop.pauli.PauliOperator].

        Args:
            parameters: Variational parameter values (see [expectation_value][]).
            atol: Terms with ``|coeff| < atol`` are dropped; ``0.0`` keeps all of them.

        Returns:
            The evolved operator (Heisenberg picture) or evolved state (Schrodinger picture).
        """

    @abstractmethod
    def _encode_terms(self, terms: Sequence[OperatorTerm]) -> list[tuple[int, ...]]:
        """Encode operator terms into the raw index tuples the engine keys terms by.

        The front-end counterpart to the decode ``evolved_operator`` performs, and what
        [evolved_operator_coefficients][] keys its probes with. Implementations *validate* canonical
        terms rather than normalizing them: the encode is order-insensitive, and a normalizing
        encode has no coefficient to put the reordering's sign on. The whole query is passed at
        once so that validation can run over all of its indices in one pass.

        Args:
            terms: The operator terms to encode, in query order.

        Returns:
            One engine index tuple per term, in query order: Majorana indices, or symplectic slots
            in the Pauli basis.
        """

    def evolved_operator_coefficients(
        self,
        terms: Iterable[OperatorTerm],
        parameters: ParameterValues = None,
    ) -> np.ndarray:
        """Return the coefficients of ``terms`` alone in the evolved operator, in the order given.

        A cheaper alternative to
        [evolved_operator][monoprop.monomial_propagator.MonomialPropagator.evolved_operator] when
        only a few terms are needed. Only those terms are decoded from the evolved operator,
        avoiding enumerating all its terms.

        Terms must be canonical; for a Majorana product that is not, use
        [Majorana.from_unsorted][monoprop.majorana.Majorana.from_unsorted] and apply the sign it
        returns. Raw index sequences are checked here, so a long query of
        [Majorana][monoprop.majorana.Majorana] terms, which are canonical by construction, skips
        that check.

        Args:
            terms: The operator terms to look up.
            parameters: Variational parameter values (see [expectation_value][]).

        Returns:
            A complex NumPy array, one coefficient per requested term, in the order requested.

        Raises:
            TypeError: If an operator term is of the wrong form for the front-end.
            ValueError: If a term is not a canonical monomial.
            RuntimeError: If a term index lies outside the propagator's own system.
        """
        slots = self._encode_terms(list(terms))
        return np.asarray(
            self._simulator.evolved_operator_coefficients(
                self._bind(parameters), slots
            ),
            dtype=complex,
        )

    def evolved_operator_contains(self, terms: Iterable[OperatorTerm]) -> np.ndarray:
        """Return whether each of ``terms`` is a term of the evolved operator, in the order given.

        In a serial run, true exactly for the terms
        [evolved_operator][monoprop.monomial_propagator.MonomialPropagator.evolved_operator] with
        ``atol=0.0`` returns, at any parameters. With an MPI communicator that call returns only the
        terms the calling rank stores, while this one answers for the whole operator: true exactly
        for the union of the terms it returns across all ranks. A term can be carried with a
        coefficient that is exactly zero at some parameters, so a zero from
        [evolved_operator_coefficients][] does not tell an absent term from a carried one; this
        does. It needs no parameters and contracts nothing: one index lookup per term, independent
        of [size][monoprop.monomial_propagator.MonomialPropagator.size], so it suits checking a few
        terms of a large operator or state without enumerating it.

        In the Heisenberg picture the identity is the core term and is always carried; in the
        Schrodinger picture it is an ordinary term of the state. Terms must be canonical, as for
        [evolved_operator_coefficients][]. With an MPI communicator the call is collective, and
        every rank returns the same answer. Every rank must pass the same terms in the same order:
        the answers are combined across ranks by position in ``terms``, not by term, so differing
        lists give wrong answers rather than an error.

        Args:
            terms: The operator terms to look up.

        Returns:
            A boolean NumPy array, one entry per requested term, in the order requested.

        Raises:
            TypeError: If an operator term is of the wrong form for the front-end.
            ValueError: If a term is not a canonical monomial.
            RuntimeError: If a term index lies outside the propagator's own system.
        """
        slots = self._encode_terms(list(terms))
        return np.asarray(self._simulator.evolved_operator_contains(slots), dtype=bool)

    def term_expectation_values(
        self,
        terms: Iterable[OperatorTerm],
        parameters: ParameterValues = None,
    ) -> np.ndarray:
        """Return the expectation value of each term, decomposing [expectation_value][] by term.

        For an observable ``O = sum_i c_i * P_i``, pass the terms ``[P_1, ..., P_m]`` to get back
        ``[v_1, ..., v_m]``, where ``v_i = <P_i>`` under the same truncated evolution as
        [expectation_value][]. Then ``<O> = sum_i c_i * v_i``. All values together cost about as
        much as one [expectation_value][] call.

        In the Heisenberg picture, pass terms of the initial observable: any other term returns a
        value that is not its expectation value, or raises if the evolution never created it. To
        evaluate a term outside the observable, add it with coefficient 0 before building the
        graph. In the Schrodinger picture, any term returns its expectation value under the
        truncated evolved state, whether or not it is in the observable.

        Args:
            terms: The terms to evaluate, canonical as for [evolved_operator_coefficients][].
            parameters: Variational parameter values (see [expectation_value][]).

        Returns:
            A complex NumPy array with one value per term, in the order given.

        Raises:
            TypeError: If a term is of the wrong form for the front-end.
            ValueError: If a term is not a canonical monomial.
            RuntimeError: In the Heisenberg picture, if a term is absent from the evolved
                operator, or once [propagate][], an in-place [contract_partially][] or
                [load_coefficients][] has replaced the operator's coefficients.
        """
        slots = self._encode_terms(list(terms))
        return np.asarray(
            self._simulator.term_expectation_values(self._bind(parameters), slots),
            dtype=complex,
        )

    @abstractmethod
    def update_initial_operator(self, new_operator: T_op) -> None:
        """Replace the *initial operator* (existing terms only).

        A re-weight, not a rebuild: the graph, its gates, and their generator coefficients are kept.
        Each concrete front-end implements this over its own operator type, encoding the terms into
        the engine's raw index tuples.

        Functionals hold the coefficients they were built with, so any created earlier are
        invalidated -- they raise instead of answering for the replaced operator.

        Args:
            new_operator: A [MajoranaOperator][monoprop.majorana.MajoranaOperator] or
                [PauliOperator][monoprop.pauli.PauliOperator], per the front-end, whose terms replace
                the matching initial-operator.

        Raises:
            RuntimeError: In the Heisenberg picture, if a term is absent from the current operator.
        """

    def size(self) -> int:
        """Number of distinct monomial terms in the simulator's current representation."""
        return self._simulator.size()

    def graph_size(self) -> tuple[int, int]:
        """Size metrics of the evolution graph.

        Returns:
            ``(n_cos_indices, n_cycles)``: *cosine-only* indices -- terms scaled by a cosine without
            being a rotation endpoint -- and rotation cycles. The cosine-only count is legitimately
            ``0`` when nothing is truncated: every anticommuting term's sine partner then survives.
        """
        return self._simulator.graph_size()

    @property
    def num_modes(self) -> int:
        """Number of fermionic modes for the simulator."""
        return self._system_size

    @property
    def graph_layers(self) -> int:
        """Number of evolved monomials (graph layers)."""
        return self._simulator.graph_layers()

    @property
    def schrodinger(self) -> bool:
        """Whether the simulator is in the Schrodinger picture (else Heisenberg)."""
        return self._simulator.schrodinger

    @property
    def cutoff(self) -> int:
        """Current cutoff value for the simulation."""
        return self._simulator.cutoff

    @cutoff.setter
    def cutoff(self, new_cutoff: int) -> None:
        self._simulator.cutoff = new_cutoff

    @property
    def lower_atol(self) -> float | None:
        """Current lower absolute tolerance for the cutoff function (``None`` if unset)."""
        return self._simulator.lower_atol

    @lower_atol.setter
    def lower_atol(self, new_lower_atol: float | None) -> None:
        self._simulator.lower_atol = new_lower_atol

    @property
    def upper_atol(self) -> float | None:
        """Current upper absolute tolerance for the cutoff function (``None`` if unset)."""
        return self._simulator.upper_atol

    @upper_atol.setter
    def upper_atol(self, new_upper_atol: float | None) -> None:
        self._simulator.upper_atol = new_upper_atol

    @property
    def max_sins(self) -> int | None:
        """Current max-sins truncation limit for [build_graph][] (``None`` if unset).

        Setting ``None`` disables it and frees the per-term sine counts. Enabling it counts every
        term that already exists as having no sine factors; lowering it does not drop existing
        terms. See [Max-sins truncation](/features/cutoff#max-sins-truncation).
        """
        return self._simulator.max_sins

    @max_sins.setter
    def max_sins(self, new_max_sins: int | None) -> None:
        self._simulator.max_sins = new_max_sins

    def reset_sin_counts(self) -> None:
        """Count every current term as having no sine factors.

        Later [build_graph][] calls then spend the whole ``max_sins`` budget afresh from the
        current operator. A no-op when ``max_sins`` is ``None``.
        """
        self._simulator.reset_sin_counts()

    @property
    def cutoff_type(self) -> str:
        """Current cutoff type, ``"length"`` or ``"support"``; read-only outside the Majorana front-end."""
        return self._simulator.cutoff_type

    def _bind(self, parameters: ParameterValues) -> list[float]:
        """Resolve ``parameters`` into a dense vector in parameter-index order.

        Accepts a [Circuit][monoprop.circuit.Circuit] (its ``parameters``), a float sequence, or
        ``None`` (an empty vector).
        """
        if isinstance(parameters, Circuit):
            parameters = parameters.parameters
        if parameters is None:
            return []
        return [float(v) for v in parameters]
