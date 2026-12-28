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

// Included only by MonomialPropagator.inl.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <exception>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "monoprop/detail/mpi/OperationFailure.h"
#include "monoprop/detail/parallel/ThreadBudget.h"
#include "monoprop/detail/sharded/Construction.h"
#include "monoprop/detail/sharded/Evaluation.h"
#include "monoprop/detail/sharded/State.h"
#include "monoprop/detail/sharded/Team.h"

/*
 * The sharded OpenMP root: MonomialPropagator over the T shard states of one rank.
 *
 * Ownership. The root owns configuration, the ordinary communicator of P ranks, the captured budget (T threads = T
 * shards), the prepared (P, T) router, the replicated identity coefficient, the initial-operator epoch, validity, and
 * this rank's T shard states (flat owners rank * T + t). It holds no operator, graph or matched marks of its own and
 * never dispatches to child propagators. Every operation that touches substantial shard state runs it on the shard's
 * owner in one operation-scoped team: seeding and copying (State.h), construction and propagation (Construction.h),
 * retained preparation, evaluation and replay (Evaluation.h), and the root's own owner phases (initial-operator
 * updates, remapping, picture copies). The caller performs only rank-level metadata work and small per-shard
 * view/callback setup before a team.
 *
 * Failure. Arguments are validated before any team. A seam returns its error after its team has joined, with
 * whether mutation began; the root transfers the mutation flag before rethrowing under run_operation_, so a
 * post-mutation failure invalidates this object (mutation_failed_) and reaches mpi::operation_failed() before any
 * result reduction, while a pre-mutation failure leaves it usable. There is no rollback.
 *
 * Ranks. Every rank constructs and calls the root collectively, with the same arguments. Rank-local results
 * (exports, contraction blocks, size() and the memory aggregates) cover this rank's shards; energies and gradients
 * are reduced over the communicator after the ascending-shard fold, with the identity once. Inside a team only the
 * primary, which is MPI's initializing thread, makes MPI calls, so MPI_THREAD_FUNNELED suffices.
 *
 * Launch contract (not checked): exactly T workers per team, OMP_DYNAMIC=FALSE and no limit below T, the same T on
 * every rank; public calls outside any OpenMP region. Checked: every MPI-using public call comes from MPI's
 * initializing thread (a wrong thread fails fast, locally), and initialized MPI provides at least FUNNELED.
 */

namespace monoprop {

template <size_t NumModes>
MonomialPropagator<NumModes>::MonomialPropagator(const OperatorDict &initial_operator,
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
                                                 std::optional<size_t> max_sins)
    : schrodinger_{schrodinger_cutoff.has_value()},
      comm_{comm},
      cutoff_{cutoff},
      lower_atol_{lower_atol},
      upper_atol_{upper_atol},
      max_sins_{max_sins},
      logical_num_modes_{logical_num_modes},
      cutoff_type_{cutoff_type},
      basis_change_{std::move(basis_change)},
      basis_{basis} {
    // The geometry is the launch's: P ranks of comm x the captured budget T. No argument or other environment variable
    // selects or checks it.
    // Before any MPI query or collective in this constructor.
    mpi::require_initializing_thread();
    // A rank that threw here would strand its peers in the routing agreement below.
    mpi::guard_distributed(comm, [] { mpi::require_thread_support(); });
    const auto ranks = static_cast<size_t>(mpi::size(comm));
    // Every rank parses its own environment; a rank that rejected it would strand its peers in the routing agreement.
    parallel_ = mpi::guard_distributed(comm, [] {
        try {
            return detail::parallel::capture_thread_budget();
        }
        catch (const std::invalid_argument &e) {
            throw PropagatorConfigError(e.what());
        }
    });
    const auto threads = static_cast<size_t>(parallel_.threads);

    if (logical_num_modes_ == 0 || logical_num_modes_ > NumModes) {
        throw PropagatorConfigError(
            std::format("logical_num_modes ({}) must be in the range [1, {}].", logical_num_modes_, NumModes));
    }
    validate_cutoff_config_(cutoff_type_, basis_change_);
    if (upper_atol.has_value() && lower_atol.has_value() && (upper_atol.value() < lower_atol.value())) {
        throw PropagatorConfigError(std::format("upper_atol ({}) must be greater than or equal to lower_atol ({}).",
                                                upper_atol.value(),
                                                lower_atol.value()));
    }
    validate_max_sins_(max_sins);

    std::optional<detail::sharded::PairedBasisBounds> paired;
    if (schrodinger_) {
        // The basis is shared by the P * T flat owners.
        paired = detail::sharded::paired_basis_bounds(*schrodinger_cutoff, logical_num_modes_, ranks * threads);
        if (!paired->countable() || paired->share >= detail::OperatorIndex<NumModes>::kIndexCeiling) {
            const auto how_many =
                paired->countable() ? std::format("{}", paired->global_terms) : std::string("more than 2^64");
            const auto per_shard = paired->countable() ? std::format("{}", paired->share) : std::string("as many");
            throw PropagatorConfigError(
                std::format("schrodinger_cutoff ({}) admits {} paired basis terms over {} active modes, about {} per "
                            "shard -- more than can be walked or addressed. Lower schrodinger_cutoff, or raise the "
                            "rank x thread count P * T (currently {}).",
                            *schrodinger_cutoff,
                            how_many,
                            logical_num_modes_,
                            per_shard,
                            ranks * threads));
        }
    }

    // Routing mode and seed agree across the communicator (collective; every rank got here on replicated input). A
    // linear router then rejects a non-power-of-two P on every rank together.
    check_routing_agreement(comm_);
    world_ = detail::sharded::PhysicalWorld::of(comm_);
    router_.emplace(routing::make_router<NumModes>(ranks, threads));

    const double core_term =
        detail::sharded::validate_initial_operator<NumModes>(initial_operator, basis_, logical_num_modes_);
    // Before seeding: the packed-row width derives from the cutoff predicate.
    regenerate_cutoff_fn_();
    const auto seed = detail::sharded::OperatorSeed<NumModes>{
        .initial_operator = initial_operator,
        .initial_state = initial_state,
        .router = *router_,
        .basis = basis_,
        .logical_num_modes = logical_num_modes_,
        .paired = paired,
        .inline_width = detail::sharded::packed_inline_width<NumModes>(schrodinger_, cutoff_fn_)};
    shards_ = detail::sharded::seed_shards<NumModes>(parallel_, seed, world_.rank);
    core_term_ = core_term;
}

template <size_t NumModes>
MonomialPropagator<NumModes>::MonomialPropagator(const MonomialPropagator &other)
    : schrodinger_(checked_source_(other).schrodinger_),
      comm_(other.comm_),
      cutoff_fn_(other.cutoff_fn_),
      cutoff_(other.cutoff_),
      lower_atol_(other.lower_atol_),
      upper_atol_(other.upper_atol_),
      max_sins_(other.max_sins_),
      core_term_(other.core_term_),
      initial_operator_epoch_(other.initial_operator_epoch_),
      heisenberg_gates_absorbed_(other.heisenberg_gates_absorbed_),
      routing_coverage_reported_(other.routing_coverage_reported_),
      logical_num_modes_(other.logical_num_modes_),
      cutoff_type_(other.cutoff_type_),
      basis_change_(other.basis_change_),
      basis_(other.basis_),
      parallel_(other.parallel_),
      router_(other.router_),
      world_(other.world_),
      // The source's budget, not a new capture: a copy keeps T.
      shards_(detail::sharded::copy_shards<NumModes>(other.parallel_, other.shards_)) {}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::mutation_failed_(std::exception_ptr error) -> void {
    invalidate_();
    // A rank-local operation (settings, the parameter mapping) may run on any thread, so no MPI call is made before
    // the thread is known: one rank has no peer to release and rethrows; above one rank only MPI's initializing thread
    // may abort the communicator, and any other thread stops this process locally.
    if (world_.ranks == 1) {
        std::rethrow_exception(std::move(error));
    }
    mpi::require_initializing_thread();
    mpi::operation_failed(comm_, std::move(error));
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::sole_shard_(const char *what) const
    -> const detail::sharded::ShardState<NumModes> & {
    require_valid_();
    if (shards_.size() != 1) {
        throw MultiShardUnsupported(std::format(
            "{} is only available when this rank holds one shard, but it holds {} (one per thread of the "
            "budget captured at construction), and no single store represents the rank. Launch with "
            "monoprop_NUM_THREADS=1 (on every rank) to inspect the raw layout, or use the shard-transparent "
            "accessors (size(), graph_size(), the memory breakdowns, evolved_operator_terms(), ...).",
            what,
            shards_.size()));
    }
    return *shards_.front();
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::sole_shard_(const char *what) -> detail::sharded::ShardState<NumModes> & {
    static_cast<void>(std::as_const(*this).sole_shard_(what)); // the checks
    return *shards_.front();
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::stored_terms() const -> std::vector<StoredTermsView<NumModes>> {
    require_valid_();
    std::vector<StoredTermsView<NumModes>> views;
    views.reserve(shards_.size());
    for (const auto &state : shards_) {
        const auto &op = state->op;
        const auto &store = *op.store;
        auto &view = views.emplace_back();
        view.positions = store.row_buffer();
        view.stride = store.stride();
        view.spilled_rows = store.spilled_rows();
        view.spilled_offsets.reserve(view.spilled_rows.size() + 1);
        view.spilled_offsets.push_back(0);
        for (const size_t row : view.spilled_rows) {
            store.for_each_position(row, [&view](size_t bit) {
                view.spilled_positions.push_back(static_cast<typename StoredTermsView<NumModes>::PosT>(bit));
            });
            view.spilled_offsets.push_back(view.spilled_positions.size());
        }
    }
    return views;
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::graph_size() const -> std::pair<size_t, size_t> {
    require_valid_();
    auto total = std::pair<size_t, size_t>{0, 0};
    for (const auto &state : shards_) {
        // May rebuild a stale inverted index (a lazy cache); construction leaves every index current.
        total.first += cos_index_count_of_(state->graph, state->op, basis_);
        total.second += state->graph.total_cycles();
    }
    return total;
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::graph_data() const -> std::vector<LayerData> {
    const auto &state = sole_shard_("graph_data()");
    return graph_data_of_(state.graph, state.op, basis_);
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::n_gates() const -> size_t {
    require_valid_();
    // Layer metadata is identical on every shard.
    const MPGraph &graph = shards_.front()->graph;
    const size_t count = graph.layers();
    size_t max_gate = 0;
    bool any = false;
    for (size_t layer = 0; layer < count; ++layer) {
        const size_t g = graph.get_layer_traversal(layer).gate_index();
        max_gate = any ? std::max(max_gate, g) : g;
        any = true;
    }
    return any ? max_gate + 1 : 0;
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::graph_gate_arrays_() const -> std::pair<VecZ, VecD> {
    return detail::gate_arrays(shards_.front()->graph);
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::report_routing_coverage_(const std::vector<VecZ> &majoranas) -> void {
    if (routing_coverage_reported_) {
        return;
    }
    const routing::Router &router = *router_;
    if (!router.is_linear()) {
        // One rank (or splitmix): no rank subspace to fall short of.
        routing_coverage_reported_ = true;
        return;
    }
    std::vector<uint64_t> shifts;
    shifts.reserve(majoranas.size());
    for (const auto &gate : majoranas) {
        shifts.push_back(static_cast<uint64_t>(router.rank_shift<NumModes>(indices_to_bitset<NumModes>(gate))));
    }
    routing_coverage_reported_ = true;
    std::ranges::sort(shifts);
    shifts.erase(std::ranges::unique(shifts).begin(), shifts.end());
    const size_t span = routing::gf2_rank(shifts);
    if (span >= router.linear_bits()) {
        return;
    }
    const auto line =
        std::format("COMMROUTE rank={} linear_bits={} shift_rank={} shifts={} ranks_per_coset={} rank_cosets={}\n",
                    mpi::rank(comm_),
                    router.linear_bits(),
                    span,
                    shifts.size(),
                    size_t{1} << span,
                    router.ranks() >> span);
    std::fputs(line.c_str(), stderr);
    std::fflush(stderr);
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::generators_(const std::vector<VecZ> &majoranas) const -> MonomialList<NumModes> {
    MonomialList<NumModes> generators;
    generators.reserve(majoranas.size());
    for (const auto &gate : majoranas) {
        generators.push_back(indices_to_bitset_checked<NumModes>(gate, 2 * logical_num_modes_));
    }
    return generators;
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::local_shard_(const Monomial<NumModes> &mono) const -> std::optional<size_t> {
    const size_t first_local = world_.rank * shards_.size();
    const size_t owner = find_rank<NumModes>(mono, *router_);
    if (owner < first_local || owner - first_local >= shards_.size()) {
        return std::nullopt;
    }
    return owner - first_local;
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::route_to_local_shards_(const MonomialList<NumModes> &keys) const
    -> std::vector<VecZ> {
    std::vector<VecZ> routed(shards_.size());
    for (size_t q = 0; q < keys.size(); ++q) {
        if (const auto shard = local_shard_(keys[q])) {
            routed[*shard].push_back(q);
        }
    }
    return routed;
}

template <size_t NumModes>
template <typename Request>
auto MonomialPropagator<NumModes>::replay_(const VecD &mapped_params, Request &&request) -> std::vector<VecD> {
    const size_t threads = shards_.size();
    std::vector<detail::sharded::ReplayRequest> requests;
    std::vector<detail::CosCallbacks> callbacks;
    requests.reserve(threads);
    callbacks.reserve(threads);
    for (size_t shard = 0; shard < threads; ++shard) {
        requests.push_back(request(shard));
        callbacks.push_back(detail::make_cos_callbacks<NumModes>(shards_[shard]->op.inverted_index(),
                                                                 requests.back().graph,
                                                                 basis_,
                                                                 detail::parallel::serial));
    }
    auto outcome = detail::sharded::replay_shards(requests, mapped_params, callbacks, parallel_, world_, rounds_.get());
    if (outcome.error) {
        std::rethrow_exception(outcome.error);
    }
    return std::move(outcome.coeffs);
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::construction_context_() const -> detail::sharded::ConstructionContext<NumModes> {
    return detail::sharded::ConstructionContext<NumModes>{.cutoff_fn = cutoff_fn_,
                                                          .router = *router_,
                                                          .lower_atol = lower_atol_,
                                                          .upper_atol = upper_atol_,
                                                          .max_sins = max_sins_,
                                                          .basis = basis_,
                                                          .schrodinger = schrodinger_,
                                                          .world = world_,
                                                          .rounds = rounds_.get()};
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::finish_construction_(const detail::sharded::ConstructionOutcome &outcome,
                                                        bool &mutation_started) -> void {
    mutation_started = mutation_started || outcome.mutation_started;
    if (outcome.error) {
        std::rethrow_exception(outcome.error);
    }
}

template <size_t NumModes>
template <typename Body>
auto MonomialPropagator<NumModes>::run_owner_phase_(Body &&body) -> void {
    const auto error =
        detail::sharded::run_team(parallel_, [&](size_t shard, detail::sharded::TeamFailure &failure) noexcept {
            // The only phase: its decision ends the sequence either way.
            static_cast<void>(detail::sharded::phase(failure, shard, [&] { body(shard); }));
        });
    if (error) {
        std::rethrow_exception(error);
    }
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::build_graph(const std::vector<VecZ> &majoranas,
                                               const VecZ &parameter_mapping,
                                               const VecD &gen_coeffs,
                                               std::optional<VecZ> gate_indices,
                                               std::optional<VecD> parameters,
                                               std::optional<size_t> only_rotate_len_k,
                                               std::optional<VecZ> block_ids,
                                               bool count_sins) -> void {
    run_operation_(true, [&](bool &mutation_started) {
        validate_only_rotate_len_k_(only_rotate_len_k, 2 * logical_num_modes_);
        if (block_ids.has_value()) {
            validate_block_ids(*block_ids, majoranas.size());
        }
        if (majoranas.empty()) {
            return;
        }
        validate_coefficient_lengths(parameter_mapping, gen_coeffs);
        const auto generators = generators_(majoranas);
        auto local_gates = gate_indices.has_value()
                               ? std::move(*gate_indices)
                               : std::views::iota(size_t{0}, majoranas.size()) | std::ranges::to<VecZ>();
        validate_gate_indices(local_gates, majoranas.size());
        VecD mapped_params;
        // Replay angles of the existing layers, exactly as contract_partially() computes them, for the seed.
        std::optional<VecD> seed_params;
        if (parameters.has_value()) {
            validate_parameters_length(*parameters, parameter_mapping);
            if (graph_layers() > 0) {
                const auto [existing_mapping, existing_gen_coeffs] = graph_gate_arrays_();
                const size_t m = expected_num_params(existing_mapping);
                if (parameters->size() < m) {
                    throw SeedParametersTooShort(std::format(
                        "Coefficient-informed build_graph() needs at least {} parameter value(s) to replay the "
                        "existing {}-layer graph as a seed, but got {}.",
                        m,
                        graph_layers(),
                        parameters->size()));
                }
                const VecD prefix(parameters->begin(), parameters->begin() + static_cast<std::ptrdiff_t>(m));
                seed_params = detail::replay_angles(prefix, existing_mapping, existing_gen_coeffs, schrodinger_);
            }
            mapped_params = map_params(*parameters, parameter_mapping, gen_coeffs, 1.0);
        }
        const size_t gate_offset = n_gates();
        for (auto &g : local_gates) {
            g += gate_offset;
        }
        report_routing_coverage_(majoranas);
        const auto ctx = construction_context_();
        const auto circuit = detail::sharded::GraphCircuit<NumModes>{
            .generators = generators,
            .parameter_mapping = parameter_mapping,
            .gen_coeffs = gen_coeffs,
            .gate_indices = local_gates,
            .only_rotate_len_k = only_rotate_len_k,
            .block_ids = block_ids ? std::span<const size_t>(*block_ids) : std::span<const size_t>{},
            .count_sins = count_sins};
        if (!parameters.has_value()) {
            finish_construction_(detail::sharded::build_graph<NumModes>(parallel_, shards_, ctx, circuit),
                                 mutation_started);
            return;
        }
        const auto informed = detail::sharded::InformedCircuit<NumModes>{
            .graph = circuit,
            .mapped_params = mapped_params,
            .seed_params = seed_params ? std::optional<std::span<const double>>(*seed_params) : std::nullopt};
        finish_construction_(detail::sharded::build_graph_informed<NumModes>(parallel_, shards_, ctx, informed),
                             mutation_started);
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::propagate(const std::vector<VecZ> &majoranas,
                                             const VecZ &parameter_mapping,
                                             const VecD &gen_coeffs,
                                             const VecD &parameters,
                                             std::optional<size_t> only_rotate_len_k) -> void {
    run_operation_(true, [&](bool &mutation_started) {
        validate_only_rotate_len_k_(only_rotate_len_k, 2 * logical_num_modes_);
        if (max_sins_.has_value()) {
            throw PropagatorConfigError("max_sins truncation applies to build_graph() only; set max_sins to None "
                                        "before calling propagate().");
        }
        if (majoranas.empty()) {
            return;
        }
        validate_coefficient_lengths(parameter_mapping, gen_coeffs);
        validate_parameters_length(parameters, parameter_mapping);
        const auto generators = generators_(majoranas);
        if (graph_layers() > 0) {
            throw GraphStateConflict(
                std::format("Cannot propagate() on top of a non-empty graph of {} layer(s): "
                            "propagate() evolves and contracts in place and assumes no stored graph. "
                            "Call contract_partially() to fold the existing graph first, or use "
                            "build_graph() to extend it.",
                            graph_layers()));
        }
        const auto mapped_params = map_params(parameters, parameter_mapping, gen_coeffs, 1.0);
        report_routing_coverage_(majoranas);
        const auto ctx = construction_context_();
        const auto circuit = detail::sharded::PropagationCircuit<NumModes>{.generators = generators,
                                                                           .mapped_params = mapped_params,
                                                                           .only_rotate_len_k = only_rotate_len_k};
        finish_construction_(detail::sharded::propagate<NumModes>(parallel_, shards_, ctx, circuit), mutation_started);
        if (!schrodinger_) {
            heisenberg_gates_absorbed_ = true;
        }
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::reset_sin_counts() -> void {
    run_operation_(false, [&](bool &mutation_started) {
        if (!max_sins_.has_value()) {
            return;
        }
        mutation_started = true;
        run_owner_phase_([&](size_t shard) { std::ranges::fill(shards_[shard]->op.sin_counts_, uint8_t{0}); });
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::set_parameter_mapping(const VecZ &parameter_mapping) -> void {
    run_operation_(false, [&](bool &mutation_started) {
        const size_t count = graph_layers();
        const size_t gates = n_gates();
        const bool per_layer = parameter_mapping.size() == count;
        if (!per_layer && parameter_mapping.size() != gates) {
            throw GraphStateConflict(std::format("parameter_mapping has {} entries; expected {} (per graph "
                                                 "layer) or {} (per gate).",
                                                 parameter_mapping.size(),
                                                 count,
                                                 gates));
        }
        mutation_started = true;
        // The LayerCore is shared and immutable, so relabelling copies it and replaces the layer's core; each owner
        // copies its own shard's cores.
        run_owner_phase_([&](size_t shard) {
            MPGraph &graph = shards_[shard]->graph;
            for (size_t layer = 0; layer < count; ++layer) {
                // Per-layer mapping in optimizer order; per-gate mapping indexed by absolute gate index.
                const size_t new_param_index = per_layer
                                                   ? parameter_mapping[count - 1 - layer]
                                                   : parameter_mapping[graph.get_layer_traversal(layer).gate_index()];
                graph.get_layer(layer).set_param_index(new_param_index);
            }
        });
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::apply_initial_operator_(const OperatorDict &op_dict)
    -> std::pair<MonomialList<NumModes>, VecD> {
    return run_operation_(true, [&](bool &mutation_started) -> std::pair<MonomialList<NumModes>, VecD> {
        // Read-only pass on the caller: every index is checked and routed with the shards' own (P, T) ownership
        // before anything, the epoch included, changes. Each rank applies its own shards' share only.
        std::vector<OperatorDict> shares(shards_.size());
        std::optional<double> new_core_term;
        for (const auto &[ind, coeff] : op_dict) {
            const auto mono = indices_to_bitset_checked<NumModes>(ind, 2 * logical_num_modes_);
            if (ind.empty()) { // the replicated identity is rank-level metadata
                new_core_term = algebra_encode_coeff<NumModes>(basis_, coeff, mono);
                continue;
            }
            if (const auto shard = local_shard_(mono)) {
                shares[*shard][bitset_to_indices<NumModes>(mono)] = coeff;
            }
        }
        // A term the operator lacks is an argument error: reject it before the epoch moves, as one shard alone would.
        for (size_t shard = 0; shard < shares.size(); ++shard) {
            shards_[shard]->op.require_updatable_terms(shares[shard], schrodinger_);
        }

        mutation_started = true;
        ++initial_operator_epoch_;
        if (new_core_term) {
            core_term_ = *new_core_term;
        }
        std::vector<std::pair<MonomialList<NumModes>, VecD>> updated(shards_.size());
        run_owner_phase_([&](size_t shard) {
            updated[shard] = shards_[shard]->op.update_initial_operator(shares[shard], schrodinger_);
        });
        // This rank's new (terms, coefficients), shard blocks in shard order.
        std::pair<MonomialList<NumModes>, VecD> merged;
        for (auto &[terms, coeffs] : updated) {
            merged.first.insert(merged.first.end(), terms.begin(), terms.end());
            merged.second.insert(merged.second.end(), coeffs.begin(), coeffs.end());
        }
        return merged;
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::prepare_retained_(std::optional<double> pare_threshold, bool &mutation_started)
    -> detail::sharded::RetainedEvaluation {
    auto [parameter_mapping, gen_coeffs] = graph_gate_arrays_();
    const auto context = detail::sharded::RetainedContext{.core_term = core_term_,
                                                          .parameter_mapping = std::move(parameter_mapping),
                                                          .gen_coeffs = std::move(gen_coeffs),
                                                          .pare_threshold = pare_threshold,
                                                          .basis = basis_,
                                                          .schrodinger = schrodinger_,
                                                          .rank = world_.rank};
    auto outcome = detail::sharded::prepare_retained<NumModes>(parallel_, shards_, context);
    mutation_started = mutation_started || outcome.mutation_started;
    if (outcome.error) {
        std::rethrow_exception(outcome.error);
    }
    return std::move(*outcome.retained);
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::evaluate_retained_(const detail::sharded::RetainedEvaluation &retained,
                                                      const VecD &params,
                                                      bool gradient,
                                                      bool *mutation_started) -> std::pair<double, VecD> {
    // Views of the retained snapshots and `params`, built for this call only. A failure up to and including the
    // evaluator's own argument checks happens before its team and mutates nothing.
    const auto requests = retained.requests(params);
    if (requests.size() == 1 && world_.ranks == 1) {
        /*
         * One shard on one rank: nothing to exchange and no team to coordinate, so the sole shard goes to the
         * low-level serial evaluator (MPFunctions.cpp), the loop the sharded phases reduce to at T = 1, without
         * their per-step publication, staging and checkpoints. Bitwise the sharded result.
         */
        detail::sharded::check_shard_request(requests.front());
        if (mutation_started != nullptr) {
            *mutation_started = true; // the evaluator warms the shard's lazy caches and the thread's scratch
        }
        try {
            if (gradient) {
                return ev_and_grad(requests.front(), comm_, retained.callbacks.front());
            }
            return {ev(requests.front(), comm_, retained.callbacks.front()), VecD{}};
        }
        catch (...) {
            if (mutation_started != nullptr) {
                throw; // the enclosing run_operation_ applies the failure policy once
            }
            mutation_failed_(std::current_exception());
        }
    }
    auto outcome = detail::sharded::evaluate_shards(requests,
                                                    retained.callbacks,
                                                    retained.options,
                                                    gradient,
                                                    world_,
                                                    rounds_.get());
    // The team has run: owners warmed their lazy caches and per-thread scratch.
    if (mutation_started != nullptr) {
        *mutation_started = true;
    }
    try {
        if (outcome.error) {
            std::rethrow_exception(outcome.error);
        }
        // Ascending-shard fold, then the physical reduction, then the identity once.
        const double local = detail::sharded::combine_contributions(outcome.contributions);
        const double expectation_value = mpi::allreduce_sum(local, comm_);
        VecD total_gradient;
        if (gradient) {
            total_gradient = detail::sharded::combine_gradients(outcome.gradients);
            if (!params.empty()) {
                mpi::allreduce_sum_inplace(total_gradient, comm_);
            }
        }
        return {retained.core_term + expectation_value, std::move(total_gradient)};
    }
    catch (...) {
        if (mutation_started != nullptr) {
            throw; // the enclosing run_operation_ applies the failure policy once
        }
        mutation_failed_(std::current_exception());
    }
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::expectation_value_functional(std::optional<double> pare_threshold)
    -> std::function<double(const VecD &)> {
    return run_operation_(true, [&](bool &mutation_started) -> std::function<double(const VecD &)> {
        // Prepared once; every call reuses the snapshots. The callbacks borrow the shards' inverted indices, so the
        // callable must not outlive this propagator.
        auto retained = std::make_shared<const detail::sharded::RetainedEvaluation>(
            prepare_retained_(pare_threshold, mutation_started));
        const auto expected_epoch = initial_operator_epoch_;
        return [owner = this, expected_epoch, retained](const VecD &params) -> double {
            owner->enter_operation_(true);
            validate_expected_initial_operator(owner->initial_operator_epoch_, expected_epoch);
            retained->validate_call(params);
            return owner->evaluate_retained_(*retained, params, /*gradient=*/false, nullptr).first;
        };
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::expectation_value_and_gradient_functional(std::optional<double> pare_threshold)
    -> std::function<std::pair<double, VecD>(const VecD &)> {
    using Functional = std::function<std::pair<double, VecD>(const VecD &)>;
    return run_operation_(true, [&](bool &mutation_started) -> Functional {
        auto retained = std::make_shared<const detail::sharded::RetainedEvaluation>(
            prepare_retained_(pare_threshold, mutation_started));
        const auto expected_epoch = initial_operator_epoch_;
        return [owner = this, expected_epoch, retained](const VecD &params) -> std::pair<double, VecD> {
            owner->enter_operation_(true);
            validate_expected_initial_operator(owner->initial_operator_epoch_, expected_epoch);
            retained->validate_call(params);
            return owner->evaluate_retained_(*retained, params, /*gradient=*/true, nullptr);
        };
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::expectation_value(const VecD &parameters) -> double {
    return run_operation_(true, [&](bool &mutation_started) -> double {
        validate_functional_call(parameters, expected_num_params(graph_gate_arrays_().first));
        // A preparation team, then one evaluation team: two operation-scoped regions, independent of depth.
        const auto retained = prepare_retained_(std::nullopt, mutation_started);
        return evaluate_retained_(retained, parameters, /*gradient=*/false, &mutation_started).first;
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::expectation_value_and_gradient(const VecD &parameters) -> std::pair<double, VecD> {
    return run_operation_(true, [&](bool &mutation_started) -> std::pair<double, VecD> {
        validate_functional_call(parameters, expected_num_params(graph_gate_arrays_().first));
        const auto retained = prepare_retained_(std::nullopt, mutation_started);
        return evaluate_retained_(retained, parameters, /*gradient=*/true, &mutation_started);
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::contract_blocks_(const VecD &parameters,
                                                    bool inplace,
                                                    bool &mutation_started,
                                                    VecD *concatenated) -> std::vector<VecD> {
    const size_t threads = shards_.size();
    // A sole block the caller does not keep is moved, which leaves the returned blocks unspecified.
    const auto concatenate = [&](std::vector<VecD> &blocks, bool keep) {
        if (concatenated == nullptr) {
            return;
        }
        if (blocks.size() == 1 && !keep) {
            *concatenated = std::move(blocks.front());
            return;
        }
        size_t total = 0;
        for (const auto &block : blocks) {
            total += block.size();
        }
        concatenated->clear();
        concatenated->reserve(total);
        for (const auto &block : blocks) {
            concatenated->insert(concatenated->end(), block.begin(), block.end());
        }
    };
    if (parameters.empty()) {
        // Nothing to replay: each owner copies its current picture (materializing pending entries, a lazy cache).
        mutation_started = true;
        std::vector<VecD> blocks(threads);
        run_owner_phase_([&](size_t shard) { blocks[shard] = shards_[shard]->op.current_picture(schrodinger_); });
        concatenate(blocks, false);
        return blocks;
    }

    const auto [parameter_mapping, gen_coeffs] = graph_gate_arrays_();
    const size_t num_layers = parameter_mapping.size();
    // Schrödinger replays the reversed window of slice_view().
    const VecD mapped_params = detail::replay_angles(parameters, parameter_mapping, gen_coeffs, schrodinger_);
    // From here the pictures and inverted indices (lazy caches) are read, and an in-place contraction consumes the
    // graphs.
    mutation_started = true;
    // An in-place contraction's sliced graphs own the consumed layers; they are bound here, before any view of them,
    // and outlive the team.
    std::vector<std::optional<MPGraph>> sliced(threads);
    auto blocks = replay_(mapped_params, [&](size_t shard) {
        auto &state = *shards_[shard];
        const VecD &picture = state.op.current_picture(schrodinger_);
        const MPGraphView view = inplace
                                     ? sliced[shard].emplace(state.graph.slice_graph(num_layers, true)).replay_view()
                                     : state.graph.slice_view(num_layers);
        return detail::sharded::ReplayRequest{.coeffs = picture, .graph = view};
    });
    concatenate(blocks, inplace);
    if (inplace) {
        // Each block replaces its own shard's picture, which owns the rows the block is indexed by.
        for (size_t shard = 0; shard < threads; ++shard) {
            auto &op = shards_[shard]->op;
            (schrodinger_ ? op.state_coeffs : op.op_coeffs) = std::move(blocks[shard]);
        }
        if (!schrodinger_) {
            heisenberg_gates_absorbed_ = true;
        }
        return {};
    }
    return blocks;
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::load_coefficients(std::span<const double> coeffs, bool forget_graph) -> void {
    run_operation_(false, [&](bool &mutation_started) {
        const size_t threads = shards_.size();
        std::vector<size_t> offsets(threads + 1, 0);
        for (size_t shard = 0; shard < threads; ++shard) {
            offsets[shard + 1] = offsets[shard] + shards_[shard]->op.size();
        }
        if (coeffs.size() != offsets.back()) {
            throw std::invalid_argument(std::format("load_coefficients expects {} coefficients (one per stored term, "
                                                    "in contract_partially's layout); got {}.",
                                                    offsets.back(),
                                                    coeffs.size()));
        }
        mutation_started = true;
        run_owner_phase_([&](size_t shard) {
            auto &state = *shards_[shard];
            // Bring the picture up to date first, as an in-place contraction does, so no pending initial entry or
            // unscored state row is applied over the loaded values later.
            static_cast<void>(state.op.current_picture(schrodinger_));
            const auto block = coeffs.subspan(offsets[shard], offsets[shard + 1] - offsets[shard]);
            auto &target = schrodinger_ ? state.op.state_coeffs : state.op.op_coeffs;
            // A vector may not be assigned from its own range; it holds the values already.
            if (block.data() != target.data()) {
                target.assign(block.begin(), block.end());
            }
            if (forget_graph) {
                state.graph = MPGraph(schrodinger_);
            }
        });
        ++initial_operator_epoch_;
        if (!schrodinger_) {
            heisenberg_gates_absorbed_ = true;
        }
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::contract_partially(const VecD &parameters, bool inplace) -> VecD {
    return run_operation_(true, [&](bool &mutation_started) -> VecD {
        validate_parameters_length(parameters, graph_gate_arrays_().first);
        VecD concatenated;
        static_cast<void>(contract_blocks_(parameters, inplace, mutation_started, &concatenated));
        return concatenated;
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::evolved_operator_terms(const VecD &parameters, double atol)
    -> std::vector<std::pair<VecZ, std::complex<double>>> {
    using Term = std::pair<VecZ, std::complex<double>>;
    return run_operation_(true, [&](bool &mutation_started) -> std::vector<Term> {
        validate_parameters_length(parameters, graph_gate_arrays_().first);
        const auto blocks = contract_blocks_(parameters, false, mutation_started, nullptr);
        std::vector<Term> terms;
        // Each shard's index decodes that shard's own block; shards in ascending order.
        for (size_t shard = 0; shard < shards_.size(); ++shard) {
            const VecD &evolved = blocks[shard];
            shards_[shard]->op.store->for_each([&](const auto &mono, size_t idx) {
                if (idx >= evolved.size()) {
                    return;
                }
                const double coeff = evolved[idx];
                if (std::abs(coeff) < atol) {
                    return;
                }
                // Round to drop anti-hermitian numerical noise (Majorana un-applies the Hermitian phase).
                const auto decoded = algebra_decode_coeff<NumModes>(basis_, coeff, mono);
                const std::complex<double> rounded(std::round(decoded.real() * 1e12) / 1e12,
                                                   std::round(decoded.imag() * 1e12) / 1e12);
                terms.emplace_back(bitset_to_indices<NumModes>(mono), rounded);
            });
        }
        return terms;
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::evolved_operator_coefficients(const VecD &parameters, const std::vector<VecZ> &terms)
    -> std::vector<std::complex<double>> {
    // Checked: these are user-supplied indices. Past the storage width the unchecked encode's bit position
    // underflows into an out-of-bounds write; between the logical and storage widths it encodes a monomial outside
    // this propagator's system, which reads back 0 instead of raising.
    const auto keys = generators_(terms);
    return run_operation_(true, [&](bool &mutation_started) -> std::vector<std::complex<double>> {
        validate_parameters_length(parameters, graph_gate_arrays_().first);
        const auto blocks = contract_blocks_(parameters, false, mutation_started, nullptr);
        std::vector<std::complex<double>> out(keys.size());
        // A key lives only on its routed owner; a key no shard of this rank holds stays 0, as
        // evolved_operator_terms() leaves it out. Rank-local, like evolved_operator_terms().
        const auto routed = route_to_local_shards_(keys);
        std::vector<Monomial<NumModes>> queries;
        std::vector<size_t> rows;
        for (size_t shard = 0; shard < shards_.size(); ++shard) {
            const VecD &evolved = blocks[shard];
            queries.clear();
            for (const size_t q : routed[shard]) {
                queries.push_back(keys[q]);
            }
            rows.resize(queries.size());
            shards_[shard]->op.store->find_batch(queries.data(), queries.size(), rows.data());
            for (size_t i = 0; i < rows.size(); ++i) {
                if (rows[i] < evolved.size()) { // kNotFound is size_t max, so this covers a miss too
                    out[routed[shard][i]] = algebra_decode_coeff<NumModes>(basis_, evolved[rows[i]], queries[i]);
                }
            }
        }
        // Round off the anti-hermitian numerical noise, as evolved_operator_terms() does.
        for (auto &coeff : out) {
            coeff = {std::round(coeff.real() * 1e12) / 1e12, std::round(coeff.imag() * 1e12) / 1e12};
        }
        // Heisenberg only: the empty monomial is the rank-level core term, never a row of a shard.
        if (!schrodinger_) {
            const auto core = core_term();
            for (size_t q = 0; q < terms.size(); ++q) {
                if (terms[q].empty()) {
                    out[q] = {core, 0.0};
                }
            }
        }
        return out;
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::locate_keys_(const MonomialList<NumModes> &keys) const -> KeyLocations {
    // Each key lives on at most one shard of one rank, its routed owner, so only that shard is searched.
    KeyLocations located;
    const size_t threads = shards_.size();
    VecD hits; // 1.0 per held key, summed over ranks, so the reduction can run on doubles
    mpi::guard_distributed(comm_, [&] {
        hits.assign(keys.size(), 0.0);
        located.routed = route_to_local_shards_(keys);
        located.rows.resize(threads);
        std::vector<Monomial<NumModes>> queries;
        for (size_t shard = 0; shard < threads; ++shard) {
            const auto &op = shards_[shard]->op;
            const auto &routed = located.routed[shard];
            auto &rows = located.rows[shard];
            queries.clear();
            for (const size_t q : routed) {
                queries.push_back(keys[q]);
            }
            rows.resize(queries.size());
            op.store->find_batch(queries.data(), queries.size(), rows.data());
            for (size_t i = 0; i < queries.size(); ++i) {
                if (rows[i] < op.size()) { // kNotFound is size_t max, so this covers a miss too
                    hits[routed[i]] = 1.0;
                }
            }
        }
    });
    mpi::allreduce_sum_inplace(hits, comm_);
    located.found =
        hits | std::views::transform([](double hit) { return hit != 0.0; }) | std::ranges::to<std::vector<bool>>();
    return located;
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::evolved_operator_contains(const std::vector<VecZ> &terms) -> std::vector<bool> {
    // Checked: these are user-supplied indices (see evolved_operator_coefficients()).
    const auto keys = generators_(terms);
    return run_operation_(true, [&](bool & /*mutation_started*/) -> std::vector<bool> {
        auto found = locate_keys_(keys).found;
        if (!schrodinger_) {
            for (size_t q = 0; q < keys.size(); ++q) {
                // The empty monomial is the rank-level core term, never a row of a shard.
                found[q] = found[q] || terms[q].empty();
            }
        }
        return found;
    });
}

template <size_t NumModes>
auto MonomialPropagator<NumModes>::term_expectation_values(const VecD &parameters, const std::vector<VecZ> &terms)
    -> std::vector<std::complex<double>> {
    return run_operation_(true, [&](bool &mutation_started) -> std::vector<std::complex<double>> {
        // Absorbed gates are no longer in the graph, so the replay would silently leave them out of every value.
        if (heisenberg_gates_absorbed_) {
            throw GraphStateConflict("term_expectation_values() is unavailable once propagate(), an in-place "
                                     "contract_partially() or load_coefficients() has replaced the coefficients of a "
                                     "Heisenberg operator, because the values would miss the absorbed gates. Call it "
                                     "after build_graph() and before contracting in place or loading.");
        }
        // Checked: these are user-supplied indices (see evolved_operator_coefficients()).
        const auto keys = generators_(terms);
        const auto [parameter_mapping, gen_coeffs] = graph_gate_arrays_();
        validate_functional_call(parameters, expected_num_params(parameter_mapping));

        // The lookup only reads the frozen stores, and the flag reduction is collective over replicated arguments, so
        // a Heisenberg miss is rejected before any mutation.
        const size_t count = keys.size();
        const size_t threads = shards_.size();
        const auto [routed, rows, found] = locate_keys_(keys);
        if (!schrodinger_) {
            for (size_t q = 0; q < count; ++q) {
                // The core term is the rank-level identity, never a row.
                if (!terms[q].empty() && !found[q]) {
                    throw detail::OperatorTermNotFound(
                        std::format("Operator term [{}] not found in the evolved operator. To evaluate a term "
                                    "outside the initial operator, add it with coefficient 0 before building the "
                                    "graph.",
                                    join_with_separator(terms[q], ", ")));
                }
            }
        }

        /*
         * The values are the gradient of expectation_value() with respect to the un-evolved operator coefficients
         * (ev_op_gradient() is the one-store form): each shard's state, swept back through its layers newest first at
         * the negated angles. The forward kernel at -theta is exactly a layer's transpose, so the sweep never divides
         * by cos theta as an inverse would. Scoring the state warms a lazy cache, hence mutation.
         */
        mutation_started = true;
        std::vector<VecD> seeds(threads);
        run_owner_phase_([&](size_t shard) {
            auto &op = shards_[shard]->op;
            if (schrodinger_) {
                seeds[shard] = op.dense_state();
                return;
            }
            const auto sparse = op.sparse_state();
            EvalState::sparse(op.size(), sparse.rows, sparse.values).scatter_into(seeds[shard]);
        });
        std::vector<VecD> values;
        if (parameters.empty()) {
            values = std::move(seeds);
        }
        else {
            const VecD mapped_params = map_params(parameters, parameter_mapping, gen_coeffs, -1.0);
            values = replay_(mapped_params, [&](size_t shard) {
                return detail::sharded::ReplayRequest{.coeffs = seeds[shard],
                                                      .graph = shards_[shard]->graph.reverse_replay_view()};
            });
        }

        VecD gathered(count, 0.0);
        for (size_t shard = 0; shard < threads; ++shard) {
            for (size_t i = 0; i < routed[shard].size(); ++i) {
                if (rows[shard][i] < values[shard].size()) {
                    gathered[routed[shard][i]] = values[shard][rows[shard][i]];
                }
            }
        }
        mpi::allreduce_sum_inplace(gathered, comm_);

        std::vector<std::complex<double>> out(count);
        for (size_t q = 0; q < count; ++q) {
            if (terms[q].empty()) { // the core term is a fixed identity, which every state reads as 1
                out[q] = 1.0;
                continue;
            }
            if (!found[q]) { // Schrödinger only: an absent term reads 0
                continue;
            }
            // The engine stores row M as the Hermitian h·M, with h = 1 or i, so gathered[q] is ⟨h·M⟩. To recover
            // ⟨M⟩ we divide by h, which is equivalent to conjugation.
            out[q] = std::conj(algebra_decode_coeff<NumModes>(basis_, gathered[q], keys[q]));
        }
        return out;
    });
}

} // namespace monoprop
