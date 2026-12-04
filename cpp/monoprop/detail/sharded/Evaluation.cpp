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

#include "monoprop/detail/sharded/Evaluation.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <format>
#include <functional>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "monoprop/detail/evolution/LayerReplay.h"
#include "monoprop/detail/evolution/RowFrameSweep.h"
#include "monoprop/detail/mpi/OperationFailure.h"

namespace monoprop::detail::sharded {

namespace {

// derive_exchange_layout() for one owner's layer, skipping its slot walk when the layer pairs no row of this owner with
// another owner (always so with one owner): every count and displacement is then zero, as derive_exchange_layout()
// computes them. Each replay step publishes one, so at small sizes the walk is a visible fixed cost per step.
auto publication_layout(const PackedCrossRankStorage &cross_rank,
                        size_t flat_owner,
                        int scale,
                        LayerExchangeLayout &out,
                        const char *what) -> void {
    const auto &occupied = cross_rank.occupied;
    if (occupied.empty() || (occupied.size() == 1 && static_cast<size_t>(occupied.front().slot) == flat_owner)) {
        const size_t ranks = cross_rank.rank_count();
        out.counts.assign(ranks, 0);
        out.displs.assign(ranks, 0);
        out.total_count = 0;
        return;
    }
    derive_exchange_layout(cross_rank, flat_owner, scale, out, what);
}

/*
 * The blocks partners published for this owner, `Scale` values per endpoint of its slot for them, read through the
 * owner's `staging`.
 *
 * Every partner's block was written by another core and is read once. Copying a run of consecutive blocks back to back
 * keeps many of those transfers in flight, where reading them inside the apply loop exposes each one, and the apply
 * then reads the run from cache. The first run is staged before the apply starts; the apply visits the partners in
 * their canonical order, so each later request either hits the current run or starts the next one. A block larger
 * than a run is not staged: it forms a run of its own, read where the partner published it. The staging is the
 * owner's, passed by reference so the copy loop does no thread-local lookup.
 */
template <size_t Scale>
auto board_reader(const EndpointBoard &board, const LayerTraversal &layer, size_t flat_owner, PartnerStaging &staging) {
    staging.position.assign(layer.cross_rank_rank_count(), 0);
    staging.blocks.clear();
    size_t total = 0;
    layer.for_each_occupied_slot([&](size_t rank, const CrossRankSlotView &slot) {
        if (rank != flat_owner) {
            staging.position[rank] = staging.blocks.size();
            staging.blocks.push_back({.rank = rank, .count = Scale * slot.sin_send_count});
            total += Scale * slot.sin_send_count;
        }
    });
    grow_to(staging.values, staging_capacity(staging_run_values, total));
    // Stage one run of consecutive blocks starting at `first`; returns the index after the run.
    const auto stage = [&board, &staging, flat_owner](size_t first) {
        auto &blocks = staging.blocks;
        const size_t room = staging.values.size();
        if (first < blocks.size() && blocks[first].count > room) {
            // Larger than a run: a run of its own, read in place.
            blocks[first].data = board.block(blocks[first].rank, flat_owner, blocks[first].count);
            return first + 1;
        }
        size_t filled = 0;
        size_t next = first;
        // The first block fits: a larger one took the branch above.
        while (next < blocks.size() && blocks[next].count <= room - filled) {
            double *const dst = staging.values.data() + filled;
            std::copy_n(board.block(blocks[next].rank, flat_owner, blocks[next].count), blocks[next].count, dst);
            blocks[next].data = dst;
            filled += blocks[next].count;
            ++next;
        }
        return next;
    };
    const size_t staged = stage(0);
    return [&staging, stage, run = size_t{0}, next = staged](size_t rank) mutable -> const double * {
        const size_t first = staging.position[rank];
        if (first < run) {
            // A later run has overwritten this block's staged values.
            throw std::logic_error(std::format("sharded replay: partner {} was read out of order", rank));
        }
        if (first >= next) {
            run = first;
            next = stage(first);
        }
        return staging.blocks[first].data;
    };
}

// One owner's working frame. Thread-local to the executing worker thread and retained across calls, as the low-level
// evaluator's per-thread eval scratch is (MPFunctions.cpp); every call rebinds it in the owner's first phase and resets
// what it reads.
struct OwnerFrame {
    VecD op;                                // the working operator, evolved in place
    VecD state;                             // gradient only: the dense working state
    ForwardScratch forward;                 // forward self sources
    replay::DerivativeSnapshotScratch snap; // reverse pre-cosine snapshots
    replay::CosRecords records;             // gradient only: selective pre-layer records
    PublishedPair published;                // read by partners
    double accumulated = 0.0;               // reverse: the raw accumulation (before ×sec) between begin and finish
    bool self_pre = false;                  // reverse: whether the self pass reads the snapshotted entry op
    std::optional<frames::FrameSweep> forward_frames; // the forward sweep's row-frame edges over the owner's graph
    std::optional<frames::FrameSweep> reverse_frames; // gradient only: the reverse pass's
    frames::FrameCheckpoints saved;                   // gradient only: the row frames the forward pass left
    VecD out;                                         // a forward pass against build time: its result, final numbering
    VecD state_in; // gradient only: the reverse pass's state input, when it injects frames
};

auto owner_frame() -> OwnerFrame & {
    static thread_local OwnerFrame frame;
    return frame;
}

// Pure argument checks, before the team.
auto same_bits(double a, double b) -> bool {
    return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b);
}

auto check_team(const char *what, parallel::Options options, size_t entries, size_t callbacks) -> void {
    if (options.threads < 1 || entries != static_cast<size_t>(options.threads)
        || callbacks != static_cast<size_t>(options.threads)) {
        throw std::invalid_argument(std::format("sharded::{}: expected {} requests and callback sets, got {} and {}",
                                                what,
                                                options.threads,
                                                entries,
                                                callbacks));
    }
}

// What every shard of one evaluation shares, decided on the caller from the replicated inputs.
struct EvaluationPlan {
    bool empty = false;          // no parameters: contract the un-evolved operator, no replay
    size_t layers = 0;           // forward steps L
    size_t steps = 0;            // L, or 2L with the reverse pass
    bool opaque = false;         // some callback set is opaque: callback work runs on the primary
    VecD mapped;                 // replay angle per forward step (layer order)
    std::vector<uint8_t> wanted; // gradient: per layer record flags
    // Gradient: reverse step j's factors, built once per call instead of twice per step on every owner.
    std::vector<replay::TrigValues> reverse;
};

auto plan_evaluation(std::span<const EvalRequest> requests,
                     std::span<const CosCallbacks> callbacks,
                     parallel::Options options,
                     bool gradient) -> EvaluationPlan {
    check_team("evaluate", options, requests.size(), callbacks.size());
    const EvalRequest &first = requests.front();
    EvaluationPlan plan;
    plan.empty = first.params.empty();
    for (const EvalRequest &request : requests) {
        // The team runs one phase sequence, so everything that shapes it must agree on every shard.
        if (!same_bits(request.e_core, first.e_core) || request.params.size() != first.params.size()
            || !std::ranges::equal(request.params, first.params, same_bits)
            || request.parameter_mapping != first.parameter_mapping
            || !std::ranges::equal(request.gen_coeffs, first.gen_coeffs, same_bits)) {
            throw std::invalid_argument(
                "sharded::evaluate: the replicated identity, parameters, mapping and generator coefficients must "
                "agree on every shard");
        }
        check_shard_request(request);
    }
    if (plan.empty) {
        return plan;
    }
    // The low-level evaluator's checks (MPFunctions.cpp), in its order: accumulate (gradient), then scale, then
    // indices.
    for (const CosCallbacks &cos : callbacks) {
        if (gradient && !cos.accumulate) {
            throw MissingLayerCallback("ev_and_grad requires a cos_acc (reverse) callback.");
        }
    }
    for (const CosCallbacks &cos : callbacks) {
        if (!cos.scale) {
            throw MissingLayerCallback("Evaluating at non-empty parameters requires a cos_scale (forward) callback.");
        }
    }
    plan.layers = first.parameter_mapping.size();
    plan.steps = gradient ? 2 * plan.layers : plan.layers;
    plan.mapped = map_params(first.params, first.parameter_mapping, first.gen_coeffs, 1.0, true);
    if (gradient) {
        plan.reverse.reserve(plan.layers);
        for (size_t j = 0; j < plan.layers; ++j) {
            plan.reverse.emplace_back(first.params[first.parameter_mapping[j]], first.gen_coeffs[j]);
        }
    }
    if (gradient && replay::plan_cos_records(plan.mapped, plan.wanted)) {
        for (const CosCallbacks &cos : callbacks) {
            if (!cos.indices) {
                throw MissingLayerCallback("A layer whose cosine vanishes requires a cos_indices (reverse) callback.");
            }
        }
    }
    plan.opaque = std::ranges::any_of(callbacks, [](const CosCallbacks &cos) { return !cos.owner_parallel; });
    return plan;
}

// One step's callback work: each owner runs its own part, or else the primary runs every owner's in shard order.
template <typename Part>
auto step_callbacks(bool owner_parallel, size_t t, size_t owners, size_t step, Part part) {
    return [=] {
        if (owner_parallel) {
            part(t, step);
        }
        else if (t == 0) {
            for (size_t s = 0; s < owners; ++s) {
                part(s, step);
            }
        }
    };
}

// The cosine pass of a forward step: `scale(layer_idx, coeffs, cos(2 * param))`.
auto forward_scale(VecD &coeffs, size_t layer_idx, double param, const LayerCosScale &scale) -> void {
    scale(layer_idx, coeffs.data(), std::cos(2 * param));
}

// The evaluation's shared, caller-owned state for one team.
struct EvaluationRun {
    std::span<const EvalRequest> requests;
    std::span<const CosCallbacks> callbacks;
    const EvaluationPlan &plan;
    bool gradient;
    size_t first_local = 0;
    ReplayRound remote{};                     // the steps' physical round; inert when P = 1
    std::vector<OwnerFrame *> frames;         // entry t written by owner t in its frame phase
    std::vector<const PublishedPair *> pairs; // entry t written by owner t in its frame phase
    std::vector<double> *contributions;       // entry t written by owner t
    std::vector<VecD> *gradients;             // entry t written by owner t

    [[nodiscard]] auto board(size_t step) const -> EndpointBoard {
        return {.owners = pairs, .buffer = step % 2, .first_local = first_local, .remote = remote.round};
    }

    // Reverse step j = step - L replays layer L - 1 - j at parameter mapping[j].
    [[nodiscard]] auto reverse_layer(size_t step) const -> size_t { return (2 * plan.layers) - 1 - step; }
    [[nodiscard]] auto reverse_trig(size_t step) const -> const replay::TrigValues & {
        return plan.reverse[step - plan.layers];
    }

    auto frame(size_t t) -> void {
        OwnerFrame &f = owner_frame();
        const EvalRequest &request = requests[t];
        if (!plan.empty) {
            f.op = request.op;
            // The owner's graph carries its own shard's row frames.
            const auto &sweep = f.forward_frames.emplace(request.graph, false);
            f.reverse_frames.emplace(request.graph, true);
            f.saved.clear();
            if (sweep.active()) {
                f.op.resize(sweep.width(request.op.size()), 0.0);
                f.out.assign(sweep.with_build_time() ? 0 : request.op.size(), 0.0);
            }
            if (gradient) {
                request.state.scatter_into(f.state);
                replay::reset_records(f.records, plan.layers);
                // An opaque set's callbacks run only on the primary, so its records keep growing on demand.
                replay::reserve_records(f.records,
                                        plan.wanted,
                                        request.graph,
                                        plan.opaque ? LayerCosCount{} : callbacks[t].count);
                (*gradients)[t].assign(request.params.size(), 0.0);
            }
        }
        f.accumulated = 0.0;
        f.self_pre = false;
        frames[t] = &f;
        pairs[t] = &f.published;
    }

    // The callback part of a begin: on the owner, or on the primary for an opaque set.
    auto callback_part(size_t s, size_t step) -> void {
        OwnerFrame &f = *frames[s];
        const EvalRequest &request = requests[s];
        const CosCallbacks &cos = callbacks[s];
        if (step < plan.layers) {
            if (gradient) {
                const frames::Edge edge = f.forward_frames ? f.forward_frames->edge(step) : frames::Edge{};
                const bool with_time = !f.forward_frames || f.forward_frames->with_build_time();
                replay::record_pre_layer(f.records,
                                         plan.wanted,
                                         request.graph,
                                         cos.indices,
                                         step,
                                         f.op,
                                         edge,
                                         with_time);
                if (step + 1 == plan.layers) {
                    replay::close_records(f.records, plan.layers);
                }
            }
            forward_scale(f.op, step, plan.mapped[step], cos.scale);
            return;
        }
        const size_t idx = reverse_layer(step);
        f.accumulated = replay::accumulate_layer_raw(f.state,
                                                     f.op,
                                                     idx,
                                                     reverse_trig(step),
                                                     replay::layer_record_in(f.records, idx),
                                                     cos.accumulate);
    }

    auto begin(size_t t, size_t step) -> void {
        OwnerFrame &f = *frames[t];
        const EvalRequest &request = requests[t];
        const size_t flat = first_local + t;
        PublishedEndpoints &out = f.published[step % 2];
        if (step < plan.layers) {
            forward_publish(f.op, request.graph.get_layer_traversal(step), flat, f.forward, out);
        }
        else {
            const size_t idx = reverse_layer(step);
            const auto layer = request.graph.get_layer_traversal(idx);
            const auto record = replay::layer_record_in(f.records, idx);
            replay::snapshot_remote_endpoints(f.state, f.op, layer, flat, f.snap);
            // The self slot reads its entry op off the post-cos slots, which a record overwrites first.
            f.self_pre = record.count > 0 && flat < layer.cross_rank_rank_count();
            if (f.self_pre) {
                replay::snapshot_self_recv_op(f.op, layer, f.snap);
            }
            // Scale 2: each rotation endpoint carries both the state and the op value.
            publication_layout(layer.cross_rank(), flat, 2, out.layout, "Layer derivative exchange");
            grow_to(out.values, out.layout.total_count);
            replay::pack_derivative_payload(f.snap, layer, flat, [&out](size_t rank) {
                return out.values.data() + out.layout.displs[rank];
            });
        }
        if (remote.round != nullptr) {
            // The callback part runs while the step's round is in flight; see run().
            remote.round->write_symmetric_rows(t, out.layout.counts);
        }
        else if (!plan.opaque) {
            callback_part(t, step);
        }
    }

    auto finish(size_t t, size_t step) -> void {
        OwnerFrame &f = *frames[t];
        const EvalRequest &request = requests[t];
        const size_t flat = first_local + t;
        const EndpointBoard published = board(step);
        if (step < plan.layers) {
            forward_finish(f.op,
                           request.graph.get_layer_traversal(step),
                           plan.mapped[step],
                           flat,
                           f.forward,
                           published);
            return;
        }
        const size_t idx = reverse_layer(step);
        const auto layer = request.graph.get_layer_traversal(idx);
        const replay::TrigValues &trig = reverse_trig(step);
        replay::EndpointContrib ep;
        if (flat < layer.cross_rank_rank_count()) {
            ep = replay::apply_self_slot_derivative_paired(f.state,
                                                           f.op,
                                                           layer,
                                                           trig,
                                                           f.self_pre ? f.snap.self_recv_op.data() : nullptr);
        }
        const auto remote =
            replay::apply_derivative_payload(f.state,
                                             f.op,
                                             layer,
                                             f.snap,
                                             trig,
                                             flat,
                                             board_reader<2>(published, layer, flat, f.forward.partners));
        ep = replay::combine_endpoint_contrib(ep, remote);
        const size_t param_ind = request.parameter_mapping[step - plan.layers];
        (*gradients)[t][param_ind] += replay::layer_derivative_from_raw(trig, f.accumulated, ep);
    }

    // Forward edge p (0 <= p <= L), before forward step p: the owner's op crosses its row frames' edges.
    auto forward_edge(size_t t, size_t p) -> void {
        OwnerFrame &f = *frames[t];
        const EvalRequest &request = requests[t];
        const auto &sweep = *f.forward_frames;
        if (!sweep.active()) {
            return;
        }
        const bool with_time = sweep.with_build_time();
        frames::cross_edge(f.op, sweep.edge(p), with_time, request.op, f.out, gradient ? &f.saved : nullptr);
        if (p == plan.layers && !with_time) {
            frames::finish_sweep(f.op, sweep, request.op.size(), f.out);
        }
    }

    // Reverse edge j (0 <= j < L), before reverse step j: op and state cross the frame edges the forward pass did.
    auto reverse_edge(size_t t, size_t j) -> void {
        OwnerFrame &f = *frames[t];
        const auto &forward = *f.forward_frames;
        if (!forward.active()) {
            return;
        }
        frames::cross_reverse_edge(f.op,
                                   f.state,
                                   f.reverse_frames->edge(j),
                                   forward.with_build_time(),
                                   f.state_in,
                                   f.saved);
    }

    auto contribution(size_t t) -> void {
        const EvalRequest &request = requests[t];
        if (plan.empty) {
            (*contributions)[t] = request.state.dot(request.op);
            return;
        }
        OwnerFrame &f = *frames[t];
        const auto &sweep = *f.forward_frames;
        // Against build time, the forward pass's working op ends in the first frame's numbering; `out` is its result.
        const VecD &evolved = sweep.active() && !sweep.with_build_time() ? f.out : f.op;
        (*contributions)[t] = gradient ? inner_product(f.state, evolved) : request.state.dot(evolved);
        if (gradient && sweep.active()) {
            if (!sweep.with_build_time()) {
                f.state_in = f.state;
            }
            f.state.resize(sweep.width(f.state.size()), 0.0);
        }
    }

    // The whole sequence of one worker: frame, then phase p = finish(p - 1), contribution at p = L, begin(p).
    auto run(size_t t, TeamFailure &failure) noexcept -> void {
        if (!phase(failure, t, [&] { frame(t); })) {
            return;
        }
        for (size_t p = 0; p <= plan.steps; ++p) {
            const bool ok = phase(failure, t, [&] {
                if (p > 0) {
                    finish(t, p - 1);
                }
                if (!plan.empty && p <= plan.layers) {
                    forward_edge(t, p);
                }
                if (p == plan.layers) {
                    contribution(t);
                }
                if (p >= plan.layers && p < plan.steps) {
                    reverse_edge(t, p - plan.layers);
                }
                if (p < plan.steps) {
                    begin(t, p);
                }
            });
            if (!ok) {
                return;
            }
            // Opaque callbacks: the primary runs every shard's callback part while the other owners wait.
            const auto callbacks_of_step =
                step_callbacks(!plan.opaque, t, frames.size(), p, [this](size_t s, size_t step) {
                    callback_part(s, step);
                });
            if (remote.round != nullptr && p < plan.steps) {
                if (!remote.run(
                        failure,
                        t,
                        [&] { pack_replay_column(*remote.round, pairs, p % 2, t); },
                        callbacks_of_step)) {
                    return;
                }
            }
            else if (plan.opaque && p < plan.steps && !phase(failure, t, callbacks_of_step)) {
                return;
            }
        }
    }
};

// The forward replay of replay_forward_in_team() and replay_shards(): phase p = finish(p - 1), begin(p).
auto forward_steps(TeamFailure &failure,
                   size_t t,
                   ForwardReplayJob &job,
                   std::span<const PublishedPair *const> pairs) noexcept -> bool {
    const size_t steps = job.params.size();
    const size_t flat = job.first_local + t;
    PhysicalExchange *const round = job.remote.round;
    const auto cosine = [&](size_t s, size_t step) {
        ForwardReplayOwner &owner = job.owners[s];
        forward_scale(*owner.coeffs, step, job.params[step], owner.callbacks->scale);
    };
    // The owner's row frames; owner-local, so their edges need no checkpoint of their own.
    const frames::FrameSweep sweep(*job.owners[t].graph, false);
    for (size_t p = 0; p <= steps; ++p) {
        const bool ok = phase(failure, t, [&] {
            ForwardReplayOwner &own = job.owners[t];
            if (p > 0) {
                const EndpointBoard board{.owners = pairs,
                                          .buffer = (p - 1) % 2,
                                          .first_local = job.first_local,
                                          .remote = round};
                forward_finish(*own.coeffs,
                               own.graph->get_layer_traversal(p - 1),
                               job.params[p - 1],
                               flat,
                               own.scratch,
                               board);
            }
            if (sweep.active()) {
                const VecD &in = *own.input;
                const bool with_time = sweep.with_build_time();
                if (p == 0) {
                    own.coeffs->resize(sweep.width(in.size()), 0.0);
                    own.ejected.assign(with_time ? 0 : in.size(), 0.0);
                }
                frames::cross_edge(*own.coeffs, sweep.edge(p), with_time, in, own.ejected);
                if (p == steps) {
                    frames::finish_sweep(*own.coeffs, sweep, in.size(), own.ejected);
                    if (!with_time) {
                        *own.coeffs = std::move(own.ejected);
                    }
                }
            }
            if (p < steps) {
                forward_publish(*own.coeffs,
                                own.graph->get_layer_traversal(p),
                                flat,
                                own.scratch,
                                own.published[p % 2]);
                if (round != nullptr) {
                    // The cosine pass runs while the step's round is in flight, below.
                    round->write_symmetric_rows(t, own.published[p % 2].layout.counts);
                }
                else if (job.owner_parallel) {
                    cosine(t, p);
                }
            }
        });
        if (!ok) {
            return false;
        }
        if (p == steps) {
            continue;
        }
        const auto cosines_of_step = step_callbacks(job.owner_parallel, t, job.owners.size(), p, cosine);
        if (round != nullptr) {
            if (!job.remote.run(failure, t, [&] { pack_replay_column(*round, pairs, p % 2, t); }, cosines_of_step)) {
                return false;
            }
        }
        else if (!job.owner_parallel && !phase(failure, t, cosines_of_step)) {
            return false;
        }
    }
    return true;
}

auto check_replay_job(const ForwardReplayJob &job) -> void {
    for (const ForwardReplayOwner &owner : job.owners) {
        if (owner.coeffs == nullptr || owner.graph == nullptr || owner.callbacks == nullptr) {
            throw std::logic_error("sharded replay: an owner entry was not filled");
        }
        if (owner.input == nullptr && frames::FrameSweep(*owner.graph, false).active()) {
            throw std::logic_error("sharded replay: a window with row frames needs its input");
        }
        if (owner.graph->layers() != job.params.size()) {
            throw std::invalid_argument(std::format("sharded replay: a window has {} layers for {} angles",
                                                    owner.graph->layers(),
                                                    job.params.size()));
        }
        if (!job.params.empty() && !owner.callbacks->scale) {
            throw MissingLayerCallback("Evaluating at non-empty parameters requires a cos_scale (forward) callback.");
        }
    }
}

// The replay round of an evaluation or a partial contraction in `world`, or none at P = 1: the owner's own (`rounds`),
// which persists across its calls, or else one for this call in `local`.
auto replay_round_for(const PhysicalWorld &world, size_t threads, PhysicalRounds *rounds, PhysicalRounds &local)
    -> PhysicalExchange * {
    if (world.ranks <= 1) {
        return nullptr;
    }
    return &(rounds != nullptr ? *rounds : local).get(PhysicalRounds::Kind::replay, world, threads);
}

auto transport_for(const PhysicalWorld &world) -> ExchangeTransport {
    return world.replay_pairwise ? ExchangeTransport::pairwise : ExchangeTransport::collective;
}

// After a failed join with requests still live, the distributed policy runs before the round is destroyed.
auto hand_off_live_failure(const std::exception_ptr &error, const PhysicalExchange *round, const PhysicalWorld &world)
    -> void {
    if (error && round != nullptr && round->live() != 0) {
        mpi::operation_failed(world.comm, error);
    }
}

} // namespace

auto check_shard_request(const EvalRequest &request) -> void {
    if (request.state.length() > request.op.size()) {
        throw EvalStateArgumentError("EvalState::dot: the operator is shorter than the state.");
    }
    if (request.params.empty()) {
        return;
    }
    if (request.graph.layers() != request.parameter_mapping.size()) {
        throw std::invalid_argument(std::format("sharded::evaluate: a graph has {} layers for {} mapped parameters",
                                                request.graph.layers(),
                                                request.parameter_mapping.size()));
    }
    if (request.gen_coeffs.size() != request.parameter_mapping.size()) {
        throw std::invalid_argument("sharded::evaluate: parameter_mapping and gen_coeffs differ in length");
    }
    for (const size_t index : request.parameter_mapping) {
        if (index >= request.params.size()) {
            throw std::invalid_argument(
                std::format("sharded::evaluate: parameter index {} is out of range for {} parameters",
                            index,
                            request.params.size()));
        }
    }
}

auto pack_replay_column(PhysicalExchange &round,
                        std::span<const PublishedPair *const> owners,
                        size_t buffer,
                        size_t shard) -> void {
    const size_t threads = round.threads();
    const auto peers = round.peers();
    for (size_t k = 0; k < peers.size(); ++k) {
        const size_t slot = (peers[k] * threads) + shard;
        const auto column = round.send_column<double>(shard, k);
        for (size_t u = 0; u < threads; ++u) {
            const auto slice = column.block(u);
            if (slice.empty()) {
                continue;
            }
            const PublishedEndpoints &out = (*owners[u])[buffer];
            std::copy_n(out.values.data() + out.layout.displs[slot], slice.size(), slice.begin());
        }
    }
}

auto forward_publish(const VecD &coeffs,
                     const LayerTraversal &layer,
                     size_t flat_owner,
                     ForwardScratch &scratch,
                     PublishedEndpoints &out) -> void {
    replay::snapshot_self_sources(coeffs, layer, scratch.self_sources);
    publication_layout(layer.cross_rank(), flat_owner, 1, out.layout, "Layer exchange");
    grow_to(out.values, out.layout.total_count);
    replay::pack_evolution_payload(coeffs, layer, flat_owner, [&out](size_t rank) {
        return out.values.data() + out.layout.displs[rank];
    });
}

auto forward_scale_mask(VecD &coeffs, const CosMask &cos, double param) -> void {
    scale_cos_mask(coeffs.data(), cos, std::cos(2 * param), parallel::serial);
}

auto forward_finish(VecD &coeffs,
                    const LayerTraversal &layer,
                    double param,
                    size_t flat_owner,
                    ForwardScratch &scratch,
                    const EndpointBoard &board) -> void {
    const double sin_val = std::sin(2 * param);
    replay::apply_evolution_payload(coeffs,
                                    layer,
                                    sin_val,
                                    flat_owner,
                                    board_reader<1>(board, layer, flat_owner, scratch.partners));
    replay::apply_self_sources(coeffs, layer, sin_val, scratch.self_sources);
}

auto replay_forward_in_team(TeamFailure &failure, size_t shard, ForwardReplayJob &job) noexcept -> bool {
    // The pair pointers are derived, not stored: every worker builds the same span over the caller's entries.
    std::vector<const PublishedPair *> pairs;
    bool ok = phase(failure, shard, [&] {
        if (shard == 0) {
            check_replay_job(job);
        }
        pairs.reserve(job.owners.size());
        for (const ForwardReplayOwner &owner : job.owners) {
            pairs.push_back(&owner.published);
        }
    });
    return ok && forward_steps(failure, shard, job, pairs);
}

auto evaluate_shards(std::span<const EvalRequest> requests,
                     std::span<const CosCallbacks> callbacks,
                     parallel::Options options,
                     bool gradient,
                     const PhysicalWorld &world,
                     PhysicalRounds *rounds) -> EvaluationOutcome {
    const EvaluationPlan plan = plan_evaluation(requests, callbacks, options, gradient);
    const size_t threads = requests.size();
    EvaluationOutcome outcome{.error = {}, .contributions = std::vector<double>(threads, 0.0), .gradients = {}};
    if (gradient) {
        outcome.gradients.resize(threads);
    }
    // Caller-owned, so its requests and staging outlive the team.
    PhysicalRounds local;
    PhysicalExchange *const round = replay_round_for(world, threads, rounds, local);
    EvaluationRun run{.requests = requests,
                      .callbacks = callbacks,
                      .plan = plan,
                      .gradient = gradient,
                      .first_local = world.rank * threads,
                      .remote = {.round = round, .transport = transport_for(world)},
                      .frames = std::vector<OwnerFrame *>(threads, nullptr),
                      .pairs = std::vector<const PublishedPair *>(threads, nullptr),
                      .contributions = &outcome.contributions,
                      .gradients = &outcome.gradients};
    // Empty parameters leave every gradient empty, as the low-level evaluator returns.
    outcome.error = run_team(options, [&run](size_t t, TeamFailure &failure) noexcept { run.run(t, failure); });
    hand_off_live_failure(outcome.error, round, world);
    return outcome;
}

auto combine_contributions(std::span<const double> contributions) -> double {
    return std::accumulate(contributions.begin(), contributions.end(), 0.0);
}

auto combine_gradients(std::span<const VecD> gradients) -> VecD {
    if (gradients.empty()) {
        return {};
    }
    const size_t length = gradients.front().size();
    if (std::ranges::any_of(gradients, [length](const VecD &g) { return g.size() != length; })) {
        throw std::invalid_argument("sharded::combine_gradients: the shards' gradients differ in length");
    }
    // Per component, a left fold in ascending shard order from 0.0.
    VecD total(length, 0.0);
    for (const VecD &g : gradients) {
        std::ranges::transform(total, g, total.begin(), std::plus{});
    }
    return total;
}

auto replay_shards(std::span<const ReplayRequest> requests,
                   std::span<const double> mapped_params,
                   std::span<const CosCallbacks> callbacks,
                   parallel::Options options,
                   const PhysicalWorld &world,
                   PhysicalRounds *rounds) -> ReplayOutcome {
    check_team("replay_shards", options, requests.size(), callbacks.size());
    const size_t threads = requests.size();
    PhysicalRounds local;
    PhysicalExchange *const round = replay_round_for(world, threads, rounds, local);
    ForwardReplayJob job{
        .params = mapped_params,
        .first_local = world.rank * threads,
        .owner_parallel = std::ranges::all_of(callbacks, [](const CosCallbacks &cos) { return cos.owner_parallel; }),
        .owners = std::vector<ForwardReplayOwner>(threads),
        .remote = {.round = round, .transport = transport_for(world)}};
    for (size_t t = 0; t < threads; ++t) {
        job.owners[t].graph = &requests[t].graph;
        job.owners[t].callbacks = &callbacks[t];
        job.owners[t].input = &requests[t].coeffs;
    }
    // Slot t is filled by owner t in its frame phase, so its storage is first touched there.
    ReplayOutcome outcome{.error = {}, .coeffs = std::vector<VecD>(threads)};
    for (size_t t = 0; t < threads; ++t) {
        job.owners[t].coeffs = &outcome.coeffs[t];
    }
    check_replay_job(job);
    outcome.error = run_team(options, [&](size_t t, TeamFailure &failure) noexcept {
        if (!phase(failure, t, [&] {
                outcome.coeffs[t] = requests[t].coeffs; // allocated on the owner
            })) {
            return;
        }
        static_cast<void>(replay_forward_in_team(failure, t, job));
    });
    hand_off_live_failure(outcome.error, round, world);
    return outcome;
}

} // namespace monoprop::detail::sharded
