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

#include "monoprop/MPFunctions.h"

#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "monoprop/Evolution.h"
#include "monoprop/detail/evolution/CosineRecomputeCallbacks.h"
#include "monoprop/detail/evolution/LayerReplay.h"
#include "monoprop/detail/evolution/RowFrameSweep.h"
#include "monoprop/detail/mpi/OperationFailure.h"

namespace monoprop {

// MissingLayerCallback and EvalStateArgumentError live in LayerReplay.h, shared with the sharded evaluator.

namespace {

// Per-thread scratch so repeated ev/grad calls stay allocation-light.
struct EvalScratch {
    VecD state;
    VecD op;
    VecD mapped_params;
    VecD gradient;
    detail::replay::CosRecords records;     ///< the selective pre-layer records of the reverse pass
    std::vector<uint8_t> cos_wanted;        ///< per layer: which records the parameters earn it
    detail::frames::FrameCheckpoints saved; ///< the row frames the forward pass left, for the reverse pass
    VecD out;                               ///< a forward pass against build time: its result, final numbering
    VecD state_in;                          ///< the reverse pass's state input, when it injects frames
};

auto eval_scratch() -> EvalScratch & {
    static thread_local EvalScratch scratch;
    return scratch;
}

// Flag the layers whose record can change an answer and empty the records; see plan_cos_records.
auto layout_cos_records(size_t layers, EvalScratch &scratch) -> bool {
    const bool any_cosine_set =
        detail::replay::plan_cos_records(std::span<const double>(scratch.mapped_params.data(), layers),
                                         scratch.cos_wanted);
    detail::replay::reset_records(scratch.records, layers);
    return any_cosine_set;
}

// Graph is traversed in simulation order but parameter_mapping is stored in optimizer order; write the
// mapped coefficients forward or reversed accordingly.
auto fill_mapped_params(VecD &result,
                        const VecD &parameters,
                        const VecZ &parameter_mapping,
                        const VecD &gen_coeffs,
                        double phase,
                        bool reverse) -> void {
    const size_t count = parameter_mapping.size();
    result.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const size_t dst = reverse ? (count - 1 - i) : i;
        result[dst] = phase * parameters[parameter_mapping[i]] * gen_coeffs[i];
    }
}

auto prepare_evolved_operator(const EvalRequest &request, mpi::Comm comm, const detail::CosCallbacks &cos, bool record)
    -> void {
    // Checked once here rather than at each caller: evolve_operator invokes cos_scale per layer, so an
    // empty callback would otherwise surface as a std::bad_function_call naming nothing.
    if (!cos.scale) {
        throw MissingLayerCallback("Evaluating at non-empty parameters requires a cos_scale (forward) callback.");
    }
    auto &scratch = eval_scratch();
    fill_mapped_params(scratch.mapped_params, request.params, request.parameter_mapping, request.gen_coeffs, 1.0, true);
    // Decided from the replicated parameters alone, so every rank rejects a missing callback together.
    const size_t layers = request.graph.layers();
    if (record && layout_cos_records(layers, scratch) && !cos.indices) {
        throw MissingLayerCallback("A layer whose cosine vanishes requires a cos_indices (reverse) callback.");
    }
    // Local work between the per-layer exchanges; each exchange guards its own in-flight phase.
    mpi::guard_distributed(comm, [&] {
        scratch.op = request.op;
        if (!record) {
            scratch.op = evolve_operator(std::move(scratch.op),
                                         request.graph,
                                         scratch.mapped_params,
                                         comm,
                                         cos.scale,
                                         request.parallel);
            return;
        }
        // Step layer by layer so each record is taken while op still holds that layer's pre-layer values. Row frames
        // move op between numberings at their edges and keep what the reverse pass cannot recover (RowFrameSweep.h).
        const detail::frames::FrameSweep sweep(request.graph, false);
        const bool with_time = sweep.with_build_time();
        const size_t rows = request.op.size();
        scratch.saved.clear();
        if (sweep.active()) {
            scratch.op.resize(sweep.width(rows), 0.0);
            scratch.out.assign(with_time ? 0 : rows, 0.0);
        }
        for (size_t i = 0; i < layers; ++i) {
            detail::frames::cross_edge(scratch.op, sweep.edge(i), with_time, request.op, scratch.out, &scratch.saved);
            detail::replay::record_pre_layer(scratch.records,
                                             scratch.cos_wanted,
                                             request.graph,
                                             cos.indices,
                                             i,
                                             scratch.op,
                                             sweep.edge(i),
                                             with_time);
            evolve_step(scratch.op, request.graph, scratch.mapped_params[i], i, comm, cos.scale, request.parallel);
        }
        detail::frames::cross_edge(scratch.op, sweep.edge(layers), with_time, request.op, scratch.out, &scratch.saved);
        if (sweep.active() && !with_time) {
            detail::frames::finish_sweep(scratch.op, sweep, rows, scratch.out);
        }
        detail::replay::close_records(scratch.records, layers);
    });
}

} // namespace

auto inner_product(const VecD &v, const VecD &w) -> double {
    const auto *v_data = v.data();
    const auto *w_data = w.data();
    double result = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        result += v_data[i] * w_data[i];
    }
    return result;
}

auto indices_above(const VecD &v, double threshold) -> VecZ {
    VecZ inds;
    inds.reserve(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        if (std::abs(v[i]) > threshold) {
            inds.push_back(i);
        }
    }
    return inds;
}

auto EvalState::sparse(size_t length, std::span<const TermIndex> rows, std::span<const double> values) -> EvalState {
    if (rows.size() != values.size()) {
        throw EvalStateArgumentError("EvalState::sparse: rows and values must have the same length.");
    }

    EvalState state;
    state.length_ = length;
    state.is_dense_ = false;
    state.rows_.reserve(rows.size());
    for (const auto row : rows) {
        const auto widened = static_cast<size_t>(row);
        if (widened >= length) {
            throw EvalStateArgumentError("EvalState::sparse: row index is out of range for the given length.");
        }
        state.rows_.push_back(widened);
    }
    state.values_.assign(values.begin(), values.end());
    return state;
}

auto EvalState::dense(VecD values) -> EvalState {
    EvalState state;
    state.length_ = values.size();
    state.is_dense_ = true;
    state.values_ = std::move(values);
    return state;
}

auto EvalState::dot(const VecD &op) const -> double {
    if (op.size() < length_) {
        throw EvalStateArgumentError("EvalState::dot: the operator is shorter than the state.");
    }
    if (is_dense_) {
        return inner_product(values_, op);
    }

    double result = 0.0;
    for (size_t k = 0; k < rows_.size(); ++k) {
        result += values_[k] * op[rows_[k]];
    }
    return result;
}

auto EvalState::scatter_into(VecD &out) const -> void {
    if (is_dense_) {
        out.assign(values_.begin(), values_.end());
        return;
    }

    // assign, not resize: `out` is scratch that arrives holding a previous, possibly longer state, and
    // every entry this state does not name must read as an exact zero.
    out.assign(length_, 0.0);
    for (size_t k = 0; k < rows_.size(); ++k) {
        out[rows_[k]] = values_[k];
    }
}

auto EvalState::indices_above(double threshold) const -> VecZ {
    if (is_dense_) {
        return monoprop::indices_above(values_, threshold);
    }
    // |0.0| exceeds a negative threshold too, so the dense scan would keep every index; match it rather
    // than silently paring against a different keep-set.
    if (threshold < 0.0) {
        VecZ all(length_);
        std::iota(all.begin(), all.end(), 0uz);
        return all;
    }

    VecZ inds;
    inds.reserve(rows_.size());
    for (size_t k = 0; k < rows_.size(); ++k) {
        if (std::abs(values_[k]) > threshold) {
            inds.push_back(rows_[k]);
        }
    }
    return inds;
}

auto map_params(const VecD &parameters,
                const VecZ &parameter_mapping,
                const VecD &gen_coeffs,
                double phase,
                bool reverse) -> VecD {
    VecD result;
    fill_mapped_params(result, parameters, parameter_mapping, gen_coeffs, phase, reverse);
    return result;
}

auto ev(const EvalRequest &request, mpi::Comm comm, const detail::CosCallbacks &cos) -> double {
    // The allreduce is unconditional: it is collective, so short-circuiting an empty local sum past it would
    // deadlock every peer.
    if (request.params.empty()) {
        const double local = mpi::guard_distributed(comm, [&] { return request.state.dot(request.op); });
        return request.e_core + mpi::allreduce_sum(local, comm);
    }

    prepare_evolved_operator(request, comm, cos, /*record=*/false);
    const double local = mpi::guard_distributed(comm, [&] { return request.state.dot(eval_scratch().op); });
    return request.e_core + mpi::allreduce_sum(local, comm);
}

auto ev_and_grad(const EvalRequest &request, mpi::Comm comm, const detail::CosCallbacks &cos)
    -> std::pair<double, VecD> {
    if (request.params.empty()) {
        const double local = mpi::guard_distributed(comm, [&] { return request.state.dot(request.op); });
        return {request.e_core + mpi::allreduce_sum(local, comm), VecD(0)};
    }

    // cos.scale is checked in prepare_evolved_operator, shared by both paths; cos.accumulate is this path's own.
    if (!cos.accumulate) {
        throw MissingLayerCallback("ev_and_grad requires a cos_acc (reverse) callback.");
    }

    // The reverse pass back-evolves the state in place, which destroys sparsity at the first layer, so
    // this path needs it dense. Densifying into the shared scratch keeps energy-only runs from ever
    // building one.
    auto &scratch = eval_scratch();
    mpi::guard_distributed(comm, [&] { request.state.scatter_into(scratch.state); });
    prepare_evolved_operator(request, comm, cos, /*record=*/true);

    auto &state_ = scratch.state;
    auto &op_ = scratch.op;
    // Against build time, the forward pass's working op ends in the first frame's numbering and its result is `out`.
    const detail::frames::FrameSweep forward(request.graph, false);
    const bool ejected = forward.active() && !forward.with_build_time();
    const auto expectation_value = mpi::allreduce_sum(inner_product(state_, ejected ? scratch.out : op_), comm);

    const auto &parameter_mapping = request.parameter_mapping;
    const detail::frames::FrameSweep reverse(request.graph, true);
    // Local work between the per-layer exchanges and before the gradient allreduce.
    mpi::guard_distributed(comm, [&] {
        if (forward.active()) {
            if (ejected) {
                scratch.state_in = state_;
            }
            state_.resize(forward.width(state_.size()), 0.0);
        }
        scratch.gradient.assign(request.params.size(), 0.0);
        for (size_t i = 0; i < parameter_mapping.size(); ++i) {
            const auto idx = parameter_mapping.size() - 1 - i;
            const auto param_ind = parameter_mapping[i];
            detail::frames::cross_reverse_edge(op_,
                                               state_,
                                               reverse.edge(i),
                                               forward.with_build_time(),
                                               scratch.state_in,
                                               scratch.saved);
            scratch.gradient[param_ind] += state_operator_derivative_local(
                state_,
                op_,
                request.graph,
                idx,
                {.gen_coeff = request.gen_coeffs[i], .param = request.params[param_ind]},
                comm,
                cos.accumulate,
                detail::replay::layer_record_in(scratch.records, idx),
                request.parallel);
        }
    });

    mpi::allreduce_sum_inplace(scratch.gradient, comm);
    return {request.e_core + expectation_value, scratch.gradient};
}

auto ev_op_gradient(const EvalRequest &request, mpi::Comm comm, const detail::CosCallbacks &cos) -> VecD {
    // ev() pushes `request.op` forward through the graph's layers, then dots the result with the state.
    // Its gradient with respect to `request.op` is that chain read backwards: the state pushed back
    // through the layers in reverse order, each transposed.
    VecD gradient;
    request.state.scatter_into(gradient);
    if (request.params.empty()) {
        return gradient;
    }
    if (!cos.scale) {
        throw MissingLayerCallback("Evaluating at non-empty parameters requires a cos_scale (forward) callback.");
    }
    // The forward kernel at −θ is exactly a layer's transpose, cosine-only rows included, so the sweep
    // never divides by cos θ as an inverse would.
    auto &mapped_params = eval_scratch().mapped_params;
    fill_mapped_params(mapped_params, request.params, request.parameter_mapping, request.gen_coeffs, -1.0, true);
    const size_t layers = request.graph.layers();
    return detail::frames::sweep(std::move(gradient), request.graph, true, [&](VecD &swept, size_t p) {
        const size_t i = layers - 1 - p;
        evolve_step(swept, request.graph, mapped_params[i], i, comm, cos.scale);
    });
}

} // namespace monoprop
