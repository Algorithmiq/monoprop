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

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstring>
#include <exception>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "monoprop/Evolution.h"
#include "monoprop/MPFunctions.h"
#include "monoprop/MPGraph.h"
#include "monoprop/TypeAliases.h"
#include "monoprop/Utilities.h"
#include "monoprop/Validation.h"
#include "monoprop/algebra/PauliAlgebra.h"
#include "monoprop/core/Monomial.h"
#include "monoprop/detail/evolution/CosineRecompute.h"
#include "monoprop/detail/mpi/MPICompat.h"
#include "monoprop/detail/mpi/MPIUtils.h"
#include "monoprop/detail/mpi/Routing.h"
#include "monoprop/detail/operator/MPOperator.h"
#include "monoprop/detail/parallel/Options.h"
#include "monoprop/detail/sharded/Construction.h"
#include "monoprop/detail/sharded/Evaluation.h"
#include "monoprop/detail/sharded/Exchange.h"
#include "monoprop/detail/sharded/State.h"

namespace monoprop {
namespace detail {
struct FusedContract;
// White-box test access; declared here and defined only by the test suite.
template <size_t NumModes>
struct PropagatorTestAccess;
} // namespace detail

/// A propagator setting is out of range, or inconsistent with another setting.
// Covers a crossed atol pair and a logical width outside [1, NumModes]; also thrown from
// MonomialPropagatorImpl.h
class PropagatorConfigError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// The propagator failed part-way through changing its state and can no longer be used.
// Thrown before any state is touched by every later state-consuming or mutating call, by copying or
// cloning it, and by the retained functionals it created. Nothing resets it: destroy the object and
// construct a new one, or keep using an independent copy made before the failure.
class InvalidPropagatorError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// A raw-layout accessor (mp_op(), indexing(), graph(), graph_data()) was called on a propagator whose rank holds more
/// than one shard. The shard count is the thread budget T captured at construction, so the remedy is a launch with
/// monoprop_NUM_THREADS=1; the shard-transparent accessors, evolved_operator_terms(),
/// evolved_operator_coefficients(), evolved_operator_contains() and term_expectation_values() work at every T.
class MultiShardUnsupported : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Read-only view of the terms one internal store holds.
///
/// Row i is a monomial: `positions[i * stride]` is its popcount c, or the maximum of PosT for a spilled row (too wide
/// to be inline); `positions[i * stride + 1 .. + c]` are its set bit positions, ascending, in a bitset of width
/// 2 * NumModes. Majorana index j sits at bit 2 * NumModes - 1 - j, and in the Pauli basis the symplectic slot j does
/// likewise. Slots past a row's popcount are unspecified. `positions` references the store's own memory and is valid
/// until the propagator next changes; the spilled arrays are copies.
template <size_t NumModes>
struct StoredTermsView {
    using PosT = typename detail::OperatorIndex<NumModes>::PosT;

    std::span<const PosT> positions;     ///< The row buffer: rows * stride entries.
    size_t stride{0};                    ///< Entries per row.
    std::vector<size_t> spilled_rows;    ///< The spilled rows, ascending.
    std::vector<size_t> spilled_offsets; ///< spilled_rows.size() + 1 offsets into spilled_positions: row
                                         ///< spilled_rows[k] holds [spilled_offsets[k], spilled_offsets[k + 1]).
    std::vector<PosT> spilled_positions; ///< The ascending set bit positions of every spilled row, concatenated
                                         ///< in spilled_rows order.
};

template <size_t NumModes>
class MonomialPropagator {
public:
    /// Collective over `comm`: every one of its P ranks constructs with the same arguments. Captures the thread budget
    /// T once, here, from monoprop_NUM_THREADS (strictly parsed) or, when the variable is unset, from
    /// omp_get_max_threads(); T is also this rank's shard count, and every rank must be launched with the same T. The
    /// router's flat owner of shard t on rank r is r * T + t.
    /// \throws PropagatorConfigError for an invalid budget or setting, before any shard is allocated.
    MonomialPropagator(const OperatorDict &initial_operator,
                       unsigned int cutoff,
                       const VecZ &initial_state,
                       std::optional<unsigned int> schrodinger_cutoff,
                       mpi::Comm comm,
                       std::optional<double> lower_atol = std::nullopt,
                       std::optional<double> upper_atol = std::nullopt,
                       CutoffType cutoff_type = CutoffType::Length,
                       std::optional<std::vector<VecZ>> basis_change = std::nullopt,
                       size_t logical_num_modes = NumModes,
                       Basis basis = Basis::Majorana,
                       std::optional<size_t> max_sins = std::nullopt);

    /// A bare integer where max_sins goes does not compile: that position held the removed partition count, so
    /// max_sins is spelled std::optional<size_t> (or std::nullopt) and an old partition count cannot become one.
    template <std::integral Integer>
    MonomialPropagator(const OperatorDict &initial_operator,
                       unsigned int cutoff,
                       const VecZ &initial_state,
                       std::optional<unsigned int> schrodinger_cutoff,
                       mpi::Comm comm,
                       std::optional<double> lower_atol,
                       std::optional<double> upper_atol,
                       CutoffType cutoff_type,
                       std::optional<std::vector<VecZ>> basis_change,
                       size_t logical_num_modes,
                       Basis basis,
                       Integer max_sins) = delete;

    virtual ~MonomialPropagator();

    /// Deep copy: clones every shard's operator store on its owner and shares the immutable graph cores; the copy
    /// starts with its own empty physical rounds. The virtual destructor suppresses implicit moves, so
    /// a "move" deep-copies. The copy keeps the source's thread budget, and with it T: nothing is re-read. Throws
    /// InvalidPropagatorError, before copying anything, if the source is invalid.
    MonomialPropagator(const MonomialPropagator &other);
    auto operator=(const MonomialPropagator &) -> MonomialPropagator & = delete;

    static constexpr auto num_modes{NumModes};
    static constexpr auto storage_num_modes{NumModes};

    auto logical_num_modes() const -> size_t { return logical_num_modes_; }

    /// Term count on this rank, summed over its shards (allreduce for global).
    auto size() const -> size_t {
        require_valid_();
        return detail::sharded::total_size(shards_);
    }

    /// (cosine-only indices, cycles) on this rank, summed over its shards; cosine-only = cos-scaled but not a
    /// rotation endpoint.
    auto graph_size() const -> std::pair<size_t, size_t>;

    /// The sole shard's graph. Launch-time T = 1 only (any P) -- see sole_shard_.
    auto graph() const -> const MPGraph & { return sole_shard_("graph()").graph; }

    /// The sole shard's operator storage. Launch-time T = 1 only (any P) -- see sole_shard_.
    auto mp_op() -> detail::MPOperator<NumModes> & { return sole_shard_("mp_op()").op; }
    auto mp_op() const -> const detail::MPOperator<NumModes> & { return sole_shard_("mp_op()").op; }

    /// This rank's graph memory, summed over its disjoint shards (each shard's graph holds its own layer cores).
    auto graph_memory_usage() const -> GraphMemoryBreakdown {
        require_valid_();
        return detail::sharded::graph_memory_usage(shards_);
    }

    /// This rank's operator memory, summed over its disjoint shards (each including its own matched marks).
    auto operator_memory_usage() const -> detail::MPOperatorMemoryBreakdown<NumModes> {
        require_valid_();
        return detail::sharded::operator_memory_usage(shards_);
    }

    /// The number of graph layers; layer metadata is identical on every shard, so it is read once, never summed.
    auto graph_layers() const -> size_t {
        require_valid_();
        return shards_.front()->graph.layers();
    }

    /// A multi-term gate spans several layers, so n_gates() <= graph_layers().
    auto n_gates() const -> size_t;

    /// Per-layer, in optimizer order (length = graph_layers()).
    auto parameter_mapping() const -> VecZ {
        require_valid_();
        return graph_gate_arrays_().first;
    }

    /// Re-wire which parameter drives each graph layer, in place. Accepts a per-layer mapping (length
    /// graph_layers(), optimizer order) or a per-gate one (length n_gates()); on a tie, per-layer wins.
    auto set_parameter_mapping(const VecZ &parameter_mapping) -> void;

    /// The sole shard's monomial → coefficient index. Launch-time T = 1 only (any P) -- see sole_shard_.
    auto indexing() -> detail::OperatorIndex<NumModes> & { return *sole_shard_("indexing()").op.store; }
    auto indexing() const -> const detail::OperatorIndex<NumModes> & { return *sole_shard_("indexing()").op.store; }

    /// Per-layer (cos_inds, local_cycles, cross_rank_sin_send, cross_rank_sin_recv) of the sole shard (launch-time
    /// T = 1 only, any P -- see sole_shard_). local_cycles is always empty: local cycles are folded into
    /// cross_rank[my_rank]. Indices are rows as the layer numbered them: under blockwise truncation, the rows of the
    /// layer's block before its end removed the retired ones (RowFrame).
    using LocalCycleData = std::tuple<size_t, size_t, int>;
    using CrossRankData = std::tuple<VecZ, VecI>; // (indices, phases)
    using LayerData =
        std::tuple<VecZ, std::vector<LocalCycleData>, std::vector<CrossRankData>, std::vector<CrossRankData>>;
    auto graph_data() const -> std::vector<LayerData>;

    auto update_lower_atol(std::optional<double> new_lower_atol) -> void {
        require_valid_();
        if (upper_atol_.has_value() && new_lower_atol.has_value() && (new_lower_atol.value() > upper_atol_.value())) {
            throw PropagatorConfigError(
                std::format("New lower_atol ({}) must be less than or equal to current upper_atol ({}).",
                            new_lower_atol.value(),
                            upper_atol_.value()));
        }
        update_setting_([&](MonomialPropagator &p) { p.lower_atol_ = new_lower_atol; });
    }

    auto update_upper_atol(std::optional<double> new_upper_atol) -> void {
        require_valid_();
        if (lower_atol_.has_value() && new_upper_atol.has_value() && new_upper_atol.value() < lower_atol_.value()) {
            throw PropagatorConfigError(
                std::format("New upper_atol ({}) must be greater than or equal to current lower_atol ({}).",
                            new_upper_atol.value(),
                            lower_atol_.value()));
        }
        update_setting_([&](MonomialPropagator &p) { p.upper_atol_ = new_upper_atol; });
    }

    /// Existing terms are not re-truncated.
    auto update_cutoff(unsigned int new_cutoff) -> void {
        update_setting_([&](MonomialPropagator &p) {
            p.cutoff_ = new_cutoff;
            p.regenerate_cutoff_fn_();
        });
    }

    /// Max-sins truncation for build_graph(): nullopt turns it off and frees every shard's per-row counts; a value
    /// in [0, kMaxSinsLimit] turns it on, and rows that exist when it is first turned on count 0 sines.
    /// Lowering it does not re-truncate existing rows. propagate() refuses a propagator that has one set.
    auto update_max_sins(std::optional<size_t> new_max_sins) -> void {
        require_valid_();
        validate_max_sins_(new_max_sins);
        update_setting_([new_max_sins](MonomialPropagator &p) {
            p.max_sins_ = new_max_sins;
            if (!new_max_sins.has_value()) {
                // Releasing a vector is rank-level bookkeeping, not owner work.
                for (auto &state : p.shards_) {
                    state->op.sin_counts_ = std::vector<uint8_t>{};
                }
            }
        });
    }

    /// Sets every row's sine count to 0, as if each row were an initial one; a no-op without max_sins.
    auto reset_sin_counts() -> void;

    /// The largest max_sins: a byte holds every count, and a count plus one sine must still fit.
    static constexpr size_t kMaxSinsLimit = 254;

    auto update_cutoff_type(CutoffType new_cutoff_type) -> void {
        require_valid_();
        validate_cutoff_config_(new_cutoff_type, basis_change_);
        update_setting_([&](MonomialPropagator &p) {
            p.cutoff_type_ = new_cutoff_type;
            p.regenerate_cutoff_fn_();
        });
    }

    /// The basis the cutoff is measured in; nullopt ⇒ the native basis.
    auto update_basis_change(std::optional<std::vector<VecZ>> new_basis_change) -> void {
        require_valid_();
        validate_cutoff_config_(cutoff_type_, new_basis_change);
        update_setting_([&](MonomialPropagator &p) {
            p.basis_change_ = new_basis_change;
            p.regenerate_cutoff_fn_();
        });
    }

    auto schrodinger() const -> bool { return schrodinger_; }

    auto basis() const -> Basis { return basis_; }

    /// The initial operator's identity coefficient: rank-level metadata, replicated, never seeded into a shard.
    auto core_term() const -> double {
        require_valid_();
        return core_term_;
    }

    auto cutoff() const -> unsigned int { return cutoff_; }

    auto lower_atol() const -> std::optional<double> { return lower_atol_; }

    auto upper_atol() const -> std::optional<double> { return upper_atol_; }

    auto max_sins() const -> std::optional<size_t> { return max_sins_; }

    auto cutoff_type() const -> CutoffType { return cutoff_type_; }

    auto basis_change() const -> std::optional<std::vector<VecZ>> { return basis_change_; }

    /// The ordinary communicator this propagator was constructed on.
    auto comm() const -> MPI_Comm { return comm_.mpi; }

    /// Build the propagation graph, one layer per generator, recording each layer's gate info
    /// (angle = parameters[mapping[i]] * gen_coeffs[i]). Accumulates across calls. `gate_indices` is
    /// 0-based per call, offset internally by the gate count already in the graph. Pass `parameters` to
    /// seed atol truncation while extending a non-empty graph. `only_rotate_len_k` applies gates to
    /// monomials of length <= k even if they anticommute; nullopt applies them without a length cap.
    /// Heisenberg consumes each call's sequence in
    /// reverse, so a forward split across calls is not equivalent; Schrodinger is front-to-back, so it is.
    /// `parameter_mapping` is taken as given: renumbering an extension onto the equivalent circuit's axis
    /// (as the Python layer does) is the caller's job.
    ///
    /// `block_ids` selects blockwise truncation: one id per monomial, contiguous runs from 0 like
    /// `gate_indices`, each run one truncation block. Inside a block the structural cutoff is suspended;
    /// once the block's last monomial in processing order (its first in circuit order in Heisenberg, its
    /// last in Schrodinger) has been applied, every row the block created that is unpaired, fails the
    /// cutoff and, in a seeded build, has |coeff| < upper_atol is retired: removed from the store, with the
    /// block's other rows moved down over it, so size() counts live rows only and a later block that creates the
    /// same monomial gives it a new row. The initial rows are never retired, and every call closes its last block.
    /// nullopt is standard truncation; one block per monomial is identical to it.
    ///
    /// With max_sins() set, each row carries the fewest sine factors on any path that reached it, and a
    /// rotation never creates a partner whose count would exceed max_sins(); a rotation into an existing
    /// row is always kept, and both endpoints keep the smaller count. `count_sins` = false makes this call's
    /// sine branches free (a partner inherits its source's count), e.g. for candidate gates appended to a
    /// built graph; the counts are still merged. It is ignored without max_sins().
    auto build_graph(const std::vector<VecZ> &majoranas,
                     const VecZ &parameter_mapping,
                     const VecD &gen_coeffs,
                     std::optional<VecZ> gate_indices = std::nullopt,
                     std::optional<VecD> parameters = std::nullopt,
                     std::optional<size_t> only_rotate_len_k = std::nullopt,
                     std::optional<VecZ> block_ids = std::nullopt,
                     bool count_sins = true) -> void;

    /// Evolve and contract immediately, without storing a graph.
    auto propagate(const std::vector<VecZ> &majoranas,
                   const VecZ &parameter_mapping,
                   const VecD &gen_coeffs,
                   const VecD &parameters,
                   std::optional<size_t> only_rotate_len_k = std::nullopt) -> void;

    auto expectation_value(const VecD &parameters) -> double;

    auto expectation_value_and_gradient(const VecD &parameters) -> std::pair<double, VecD>;

    /// `pare_threshold` is the edge-retention cutoff for a masked plan; nullopt keeps the exact graph.
    auto expectation_value_functional(std::optional<double> pare_threshold = std::nullopt)
        -> std::function<double(const VecD &)>;

    auto expectation_value_and_gradient_functional(std::optional<double> pare_threshold = std::nullopt)
        -> std::function<std::pair<double, VecD>(const VecD &)>;

    /// Contract the graph into the operator (Heisenberg) or state (Schrodinger). `inplace` consumes the
    /// graph and updates internal state; otherwise nothing is mutated. Core term excluded either way.
    /// Rank-local: each store's coefficients are positioned by its own index, and the result concatenates this
    /// rank's blocks in ascending shard order. The order is stable for a fixed launch
    /// geometry (P, T), but positions are not comparable across geometries -- changing T changes which shard owns a
    /// term. Use evolved_operator_terms() when positions must mean something.
    auto contract_partially(const VecD &parameters, bool inplace) -> VecD;

    /// Replace the evolved coefficients -- the operator's in Heisenberg, the state's in Schrodinger -- with `coeffs`,
    /// laid out as contract_partially() returns them: this rank's shard blocks in ascending shard order, size()
    /// entries in total. With `forget_graph` the graph is dropped as by an in-place contraction; otherwise it replays
    /// on top of the loaded values. Every rank calls it with the same `forget_graph`, each passing its own blocks; it
    /// makes no MPI call. A length other than size() throws std::invalid_argument before anything changes. Afterwards
    /// earlier functionals reject calls and term_expectation_values() refuses in Heisenberg.
    auto load_coefficients(std::span<const double> coeffs, bool forget_graph) -> void;

    /// Read-only views of the terms of every store of this rank, in shard order: the order contract_partially()
    /// concatenates its blocks in, so row i of store s holds the coefficient at offset(s) + i, offset(s) being the
    /// summed sizes of the earlier stores. Rank-local. The views reference the stores' memory and are valid until
    /// the propagator next changes (build_graph(), propagate(), an in-place contract_partially(),
    /// update_initial_operator(), truncation).
    auto stored_terms() const -> std::vector<StoredTermsView<NumModes>>;

    /// Decoded (indices, coefficient) terms with |coeff| >= atol (atol = 0 keeps stored zeros), over every store of
    /// this rank, each decoded by its own index; rank-local, so the global operator is the union over ranks.
    /// Coefficients are rounded to 1e-12. Contracts non-inplace. Core term excluded.
    auto evolved_operator_terms(const VecD &parameters, double atol)
        -> std::vector<std::pair<VecZ, std::complex<double>>>;

    /// As evolved_operator_terms(), but only for requested terms. Keys must be canonical.
    auto evolved_operator_coefficients(const VecD &parameters, const std::vector<VecZ> &terms)
        -> std::vector<std::complex<double>>;

    /// Whether each of `terms` is a term of the evolved operator (Heisenberg) or state (Schrodinger), in query
    /// order: whether evolved_operator_terms() at atol = 0 returns it on some rank, at any parameters, so a term
    /// whose coefficient is zero at the parameters of interest still counts. In Heisenberg the empty term is the
    /// core term, which evolved_operator_terms() leaves out, and always counts. Needs no parameters and never
    /// contracts: one index lookup per key, independent of size(). Keys must be canonical. Collective, and the result
    /// is global: every rank returns every key's answer. Every rank must pass the same `terms` in the same order (not
    /// checked): the flags are reduced by query position, not by key, so differing lists give wrong answers rather than
    /// an error.
    auto evolved_operator_contains(const std::vector<VecZ> &terms) -> std::vector<bool>;

    /// The expectation value of each of `terms` under the truncated evolution, in query order. If `terms`
    /// are the initial operator's terms, expectation_value() is the sum of their coefficients times these
    /// values. All values come from one adjoint replay of the graph over every shard. Keys must be canonical.
    /// Collective, and the result is global: every rank returns every key's value.
    ///
    /// In Heisenberg, only initial-operator terms give their true expectation value: a row created
    /// mid-circuit gives the derivative of expectation_value() with respect to its coefficient, and a term
    /// absent from the evolved operator throws OperatorTermNotFound. Throws GraphStateConflict once
    /// propagate(), an in-place contract_partially() or load_coefficients() has replaced the operator's coefficients.
    ///
    /// In Schrodinger, any term gives its expectation value under the truncated evolved state, and an
    /// absent term reads 0.
    auto term_expectation_values(const VecD &parameters, const std::vector<VecZ> &terms)
        -> std::vector<std::complex<double>>;

    virtual auto update_initial_operator(const OperatorDict &op_dict) -> void { apply_initial_operator_(op_dict); }

protected:
    virtual auto clone_() const -> std::unique_ptr<MonomialPropagator<NumModes>> {
        return std::make_unique<MonomialPropagator<NumModes>>(*this);
    }

    /// Distribute op_dict across ranks and apply this rank's share; returns its new (terms, coeffs)
    /// so caches can refresh.
    auto apply_initial_operator_(const OperatorDict &op_dict) -> std::pair<MonomialList<NumModes>, VecD>;

    bool schrodinger_;
    mpi::Comm comm_; // the ordinary communicator of the P ranks
    CutoffFn<NumModes> cutoff_fn_;

private:
    unsigned int cutoff_;

    std::optional<double> lower_atol_, upper_atol_;
    // Max-sins truncation (build_graph only): nullopt is off. The counts live on the shards' operators.
    std::optional<size_t> max_sins_;
    double core_term_{0.0};

    // Bumped by every initial-operator re-weight. A functional snapshots the operator coefficients, so
    // it captures this and rejects a later call once it moves, as it does for a rebuilt graph.
    size_t initial_operator_epoch_{0};

    // Whether term_expectation_values() must refuse: set once a Heisenberg operator has absorbed gates in
    // place (propagate(), an in-place contract_partially(), or load_coefficients()). The values need those
    // gates' adjoint, which is not kept, so the flag is never cleared, not even by update_initial_operator().
    bool heisenberg_gates_absorbed_{false};

    bool routing_coverage_reported_{false}; // report_routing_coverage_ warns once per propagator

    size_t logical_num_modes_{NumModes};

    CutoffType cutoff_type_;
    std::optional<std::vector<VecZ>> basis_change_;

    // Immutable after construction.
    Basis basis_{Basis::Majorana};

    friend struct detail::PropagatorTestAccess<NumModes>;

    // This object's thread budget, captured once at construction and kept by copies and retained functionals; its
    // thread count is the shard count T.
    detail::parallel::Options parallel_{};
    // Set when an operation fails after it started changing state; never cleared (see require_valid_).
    bool invalid_{false};

    /// Throw InvalidPropagatorError if a failed operation left this object's state unusable.
    auto require_valid_() const -> void;

    /// Mark this object unusable. Called from a failure path, before the failure is reported or rethrown.
    auto invalidate_() noexcept -> void { invalid_ = true; }

    /// Entry check for a state operation: the initializing-thread rule (MPI-using operations; a wrong thread fails
    /// fast, locally, before any MPI call), then validity.
    auto enter_operation_(bool uses_mpi) const -> void;

    /// A failure after mutation started: invalidate, then rethrow the original on one rank; above one rank abort the
    /// communicator (mpi::operation_failed) from MPI's initializing thread, or stop this process from any other
    /// thread (mpi::require_initializing_thread).
    [[noreturn]] auto mutation_failed_(std::exception_ptr error) -> void;

    /// Run one state operation. `body(mutation_started)` validates first and sets `mutation_started`
    /// immediately before its first change to any cache, state or workspace. A failure before that
    /// rethrows and leaves the object usable; a failure after it goes to mutation_failed_().
    template <typename Body>
    auto run_operation_(bool uses_mpi, Body &&body) -> decltype(auto);

    /// `other`, once checked valid; used first in the copy constructor's member initializers.
    static auto checked_source_(const MonomialPropagator &other) -> const MonomialPropagator &;

    auto regenerate_cutoff_fn_() -> void;

    static auto validate_max_sins_(std::optional<size_t> max_sins) -> void {
        if (max_sins.has_value() && *max_sins > kMaxSinsLimit) {
            throw PropagatorConfigError(std::format("max_sins ({}) must be at most {}.", *max_sins, kMaxSinsLimit));
        }
    }

    /// Reject a (cutoff_type, basis_change) pair this algebra or system size cannot honour.
    auto validate_cutoff_config_(CutoffType cutoff_type, const std::optional<std::vector<VecZ>> &basis_change) const
        -> void;

    // Warns once if this call's generator shifts do not span all log2(R) rank bits.
    auto report_routing_coverage_(const std::vector<VecZ> &majoranas) -> void;

    // Reconstruct the optimizer-order (parameter_mapping, gen_coeffs) arrays from the layers' gate info.
    auto graph_gate_arrays_() const -> std::pair<VecZ, VecD>;

    /// graph_data() of one store: its graph's layers, with cosine sets read from the stored masks or folded over
    /// the store's inverted index.
    static auto graph_data_of_(const MPGraph &graph, const detail::MPOperator<NumModes> &op, Basis basis)
        -> std::vector<LayerData>;

    /// Cosine-only index count of one store's graph; see graph_size().
    static auto cos_index_count_of_(const MPGraph &graph, const detail::MPOperator<NumModes> &op, Basis basis)
        -> size_t;

    // Flat-owner routing at geometry (P, T): P = comm_'s size, T = the captured budget. Prepared once on the caller at
    // construction and used for seeding, construction and initial-operator updates.
    std::optional<routing::Router> router_;
    // This rank among comm_'s P, with the communicator-agreed replay transport; read once, on the caller, at
    // construction. Copies keep it: they share comm_.
    detail::sharded::PhysicalWorld world_{};
    // This owner's physical rounds, reused by every multi-rank operation (construction, evaluation, replay) and by its
    // functionals, so their staging persists across calls. Never shared: a copy starts with its own empty set.
    std::unique_ptr<detail::sharded::PhysicalRounds> rounds_ = std::make_unique<detail::sharded::PhysicalRounds>();
    // The T shard states of this rank, shard t at flat owner t; one per worker of the captured budget. Declared
    // last, so a copy validates its source (checked_source_, first initializer) before allocating any shard.
    detail::sharded::Shards<NumModes> shards_;

    /// The only shard, for the raw-layout accessors.
    /// \throws InvalidPropagatorError if invalid (checked first); MultiShardUnsupported unless launched with T = 1:
    ///         there is no single store to hand out, and shard 0 alone is not this rank's operator.
    auto sole_shard_(const char *what) const -> const detail::sharded::ShardState<NumModes> &;
    auto sole_shard_(const char *what) -> detail::sharded::ShardState<NumModes> &;

    // Settings are root-only: the shards hold mathematical state, and every construction reads the root's values.
    auto update_setting_(const std::function<void(MonomialPropagator &)> &mutate) -> void {
        require_valid_();
        try {
            mutate(*this);
        }
        catch (...) {
            mutation_failed_(std::current_exception());
        }
    }

    /// Converted generators; rejects an index outside the system, so callers convert before any gate runs.
    auto generators_(const std::vector<VecZ> &majoranas) const -> MonomialList<NumModes>;

    /// The shard of this rank that owns `mono` under the (P, T) router, or nullopt when another rank owns it.
    auto local_shard_(const Monomial<NumModes> &mono) const -> std::optional<size_t>;

    /// Positions of `keys`, ascending, grouped by their owning shard of this rank (local_shard_()).
    auto route_to_local_shards_(const MonomialList<NumModes> &keys) const -> std::vector<VecZ>;

    /// Where query keys sit in this rank's stores, and whether any rank holds them.
    struct KeyLocations {
        std::vector<VecZ> routed;              ///< route_to_local_shards_() of the keys.
        std::vector<std::vector<size_t>> rows; ///< rows[shard][i]: the row of key routed[shard][i], or a miss.
        std::vector<bool> found;               ///< Whether some rank's store holds each key; global.
    };

    /// Look `keys` up in the stores of their owning shards. Reads only the frozen stores, so it never mutates.
    /// Collective: the found flags are reduced over every rank, and a rank-local failure ahead of the reduction is
    /// guarded so it cannot strand the peers in it.
    auto locate_keys_(const MonomialList<NumModes> &keys) const -> KeyLocations;

    /// The construction seam's read-only rank-level configuration.
    auto construction_context_() const -> detail::sharded::ConstructionContext<NumModes>;

    /// Transfer a construction outcome to run_operation_: mutation flag first, then the original error.
    static auto finish_construction_(const detail::sharded::ConstructionOutcome &outcome, bool &mutation_started)
        -> void;

    /// Run `body(shard)` once on every owner, in one team of the captured budget.
    /// \throws The lowest failing owner's original exception, after the join.
    template <typename Body>
    auto run_owner_phase_(Body &&body) -> void;

    /// Snapshot, optionally pare and build callbacks for every shard (prepare_retained), transferring the outcome.
    auto prepare_retained_(std::optional<double> pare_threshold, bool &mutation_started)
        -> detail::sharded::RetainedEvaluation;

    /// One evaluation of `retained` at `params`, already validated: one team, then the ordered fold, the physical
    /// reduction and the identity once. A failure before the team (request views, the evaluator's argument checks)
    /// propagates and mutates nothing. A failure from the team on -- a phase error, the fold, the reduction --
    /// follows the post-mutation policy, because the team touched the owners' lazy caches: inside an operation
    /// (`mutation_started` non-null) the flag is set and the error rethrown for run_operation_; from a functional
    /// (null) it goes to mutation_failed_() here.
    auto evaluate_retained_(const detail::sharded::RetainedEvaluation &retained,
                            const VecD &params,
                            bool gradient,
                            bool *mutation_started) -> std::pair<double, VecD>;

    /// Per-shard evolved coefficients at validated `parameters` (contract_partially's blocks, in shard order).
    /// Sets `mutation_started` before the first cache or graph change; inplace consumes the graph and stores the
    /// blocks only once concatenation can no longer fail. With `concatenated`, the returned blocks are unspecified.
    auto contract_blocks_(const VecD &parameters, bool inplace, bool &mutation_started, VecD *concatenated)
        -> std::vector<VecD>;

    /// Replay every shard's `request(shard)` at `mapped_params` in one team, with serial cosine callbacks over the
    /// shard's inverted index, built in shard order after its request.
    /// \returns The evolved blocks, in shard order.
    /// \throws The replay's original error, after the join.
    template <typename Request>
    auto replay_(const VecD &mapped_params, Request &&request) -> std::vector<VecD>;
};

} // namespace monoprop

// inline implementation
#include "monoprop/detail/monomial_propagator/MonomialPropagator.inl"
