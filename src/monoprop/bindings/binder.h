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
#include <cctype>
#include <complex>
#include <cstdint>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "monoprop/MonomialPropagator.h"
#include "monoprop/detail/mpi/MPICompat.h"

namespace nb = nanobind;
using namespace nanobind::literals;

namespace monoprop::bindings::detail {
/** @brief Converts the Python `comm` argument to the handle this module's core takes.
 *
 * Defined in comm_serial.cpp or comm_mpi.cpp; every extension module compiles exactly one.
 * The serial module accepts only None and MPI modules only an mpi4py communicator; both throw
 * nb::type_error otherwise.
 */
auto get_mpi_comm(nb::object obj) -> MPI_Comm;

/** @brief Prepares the communicator bridge while the extension module initialises.
 *
 * Imports mpi4py's C API in MPI modules and does nothing in the serial module.
 * Throws nb::python_error when the import fails.
 */
auto init_comm_bridge() -> void;

auto cutoff_type_str_2_enum(const std::string &cutoff_type) -> CutoffType;
auto cutoff_type_enum_2_str(CutoffType cutoff_type) -> std::string;

auto basis_str_2_enum(const std::string &basis) -> Basis;
auto basis_enum_2_str(Basis basis) -> std::string;

/** @brief A read-only NumPy view of `values`, a member of the bound object `owner`, which the array keeps alive. */
template <typename T, typename Owner>
auto member_array(const std::vector<T> &values, const Owner &owner) -> nb::ndarray<nb::numpy, const T, nb::ndim<1>> {
    return {values.data(), {values.size()}, nb::find(owner)};
}

/** @brief Binds StoredTermsView; its arrays are read-only and keep the view alive. */
template <size_t NumModes>
auto bind_stored_terms_view(nb::module_ &mod) -> void {
    using View = StoredTermsView<NumModes>;
    using Positions = nb::ndarray<nb::numpy, const typename View::PosT, nb::ndim<2>>;

    nb::class_<View>(mod, std::format("StoredTermsView{:03d}", NumModes).c_str())
        .def_prop_ro(
            "positions",
            [](const View &self) {
                return Positions(self.positions.data(),
                                 {self.positions.size() / self.stride, self.stride},
                                 nb::find(self));
            },
            "The row buffer, one row per term, without a copy")
        .def_prop_ro(
            "spilled_rows",
            [](const View &self) { return member_array(self.spilled_rows, self); },
            "The spilled rows, ascending")
        .def_prop_ro(
            "spilled_offsets",
            [](const View &self) { return member_array(self.spilled_offsets, self); },
            "Where each spilled row starts in spilled_positions, and the end")
        .def_prop_ro(
            "spilled_positions",
            [](const View &self) { return member_array(self.spilled_positions, self); },
            "The set bit positions of every spilled row, concatenated");
}

/** @brief The operator memory breakdown as the dict `operator_memory_breakdown()` returns. */
template <size_t NumModes>
auto operator_breakdown_dict(const monoprop::detail::MPOperatorMemoryBreakdown<NumModes> &b)
    -> std::map<std::string, size_t, std::less<>> {
    return std::map<std::string, size_t, std::less<>>{{"operator_terms_bytes", b.operator_terms_bytes},
                                                      {"op_coeffs_bytes", b.op_coeffs_bytes},
                                                      {"state_coeffs_bytes", b.state_coeffs_bytes},
                                                      {"indexing_bytes", b.indexing_bytes},
                                                      {"init_operator_bytes", b.init_operator_bytes},
                                                      {"initial_state_bytes", b.initial_state_bytes},
                                                      {"inverted_index_bytes", b.inverted_index_bytes},
                                                      {"matched_scratch_bytes", b.matched_scratch_bytes},
                                                      {"sin_count_bytes", b.sin_count_bytes},
                                                      {"total_bytes", b.total_bytes()},
                                                      // Diagnostics, outside total_bytes().
                                                      {"d_invidx_dense_bytes", b.inverted_index_dense_bytes},
                                                      {"d_invidx_sparse_bytes", b.inverted_index_sparse_bytes},
                                                      {"d_invidx_dense_columns", b.inverted_index_dense_columns},
                                                      {"d_terms_slack_bytes", b.operator_terms_slack_bytes},
                                                      {"d_state_coeffs_nonzero", b.state_coeffs_nonzero},
                                                      {"d_init_operator_entries", b.init_operator_entries},
                                                      {"d_retired_rows", b.retired_rows}};
}

template <size_t NumModes>
auto bind_monomial_propagator(nb::module_ &mod) -> void {
    using namespace monoprop;

    bind_stored_terms_view<NumModes>(mod);

    auto name = std::format("MonomialPropagator{:03d}", NumModes);
    auto cls = nb::class_<MonomialPropagator<NumModes>>(mod, name.c_str());

    cls.def(
        "__init__",
        [](MonomialPropagator<NumModes> *t,
           const std::map<std::vector<size_t>, std::complex<double>> &initial_operator,
           unsigned int cutoff,
           const std::vector<size_t> &initial_state,
           nb::object py_comm,
           std::optional<unsigned int> schrodinger_cutoff,
           std::optional<double> lower_atol,
           std::optional<double> upper_atol,
           const std::string &cutoff_type,
           std::optional<std::vector<std::vector<size_t>>> basis_change,
           size_t logical_num_modes,
           const std::string &basis,
           std::optional<size_t> max_sins) {
            new (t) MonomialPropagator<NumModes>(initial_operator,
                                                 cutoff,
                                                 initial_state,
                                                 schrodinger_cutoff,
                                                 get_mpi_comm(py_comm),
                                                 lower_atol,
                                                 upper_atol,
                                                 cutoff_type_str_2_enum(cutoff_type),
                                                 basis_change,
                                                 logical_num_modes,
                                                 basis_str_2_enum(basis),
                                                 max_sins);
        },
        "initial_operator"_a,
        "cutoff"_a,
        "initial_state"_a,
        "comm"_a = nb::none(),
        "schrodinger_cutoff"_a = std::nullopt,
        "lower_atol"_a = std::nullopt,
        "upper_atol"_a = std::nullopt,
        "cutoff_type"_a = "length",
        "basis_change"_a = std::nullopt,
        "logical_num_modes"_a = NumModes,
        "basis"_a = "majorana",
        // Keyword-only: a positional value here would land where the removed partition count went.
        nb::kw_only(),
        "max_sins"_a = std::nullopt,
        "Instantiate the simulator; its shard count is the thread budget captured from monoprop_NUM_THREADS.");

    cls.def("build_graph",
            &MonomialPropagator<NumModes>::build_graph,
            "majoranas"_a,
            "parameter_mapping"_a,
            "gen_coeffs"_a,
            "gate_indices"_a = std::nullopt,
            "parameters"_a = std::nullopt,
            "only_rotate_len_k"_a = std::nullopt,
            "block_ids"_a = std::nullopt,
            "count_sins"_a = true,
            "Build the propagation graph, recording per-layer gate information");

    // Deep copy: the operator store is cloned once, the immutable graph layer cores are shared. Returned by owning
    // pointer: a returned value would be copied again into the Python object (the class has no move constructor).
    cls.def(
        "__deepcopy__",
        [](const MonomialPropagator<NumModes> &self, nb::handle) { return new MonomialPropagator<NumModes>(self); },
        "memo"_a = nb::none(),
        nb::rv_policy::take_ownership);

    // A contiguous float64 array is read in place, without a per-element conversion.
    cls.def(
        "load_coefficients",
        [](MonomialPropagator<NumModes> &self,
           const nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> &coeffs,
           bool forget_graph) { self.load_coefficients({coeffs.data(), coeffs.shape(0)}, forget_graph); },
        "coeffs"_a,
        "forget_graph"_a = false,
        "Replace the evolved coefficients (contract_partially's layout), optionally dropping the graph");

    // The row buffers are viewed in place, so each view keeps this propagator alive.
    cls.def(
        "stored_terms",
        [](const MonomialPropagator<NumModes> &self) {
            const nb::object owner = nb::find(self);
            nb::typed<nb::list, StoredTermsView<NumModes>> entries;
            for (auto &view : self.stored_terms()) {
                const nb::object entry = nb::cast(std::move(view));
                nb::keep_alive_obj(entry, owner);
                entries.append(entry);
            }
            return entries;
        },
        "Read-only views of the stored terms of every store, in contract_partially's store order");

    cls.def("propagate",
            &MonomialPropagator<NumModes>::propagate,
            "majoranas"_a,
            "parameter_mapping"_a,
            "gen_coeffs"_a,
            "parameters"_a,
            "only_rotate_len_k"_a = std::nullopt,
            "Evolve and contract immediately without storing a graph");

    cls.def("expectation_value",
            &MonomialPropagator<NumModes>::expectation_value,
            "parameters"_a,
            "Expectation value at the given variational parameters");

    cls.def("expectation_value_and_gradient",
            &MonomialPropagator<NumModes>::expectation_value_and_gradient,
            "parameters"_a,
            "Expectation value and its gradient at the given variational parameters");

    cls.def("expectation_value_functional",
            &MonomialPropagator<NumModes>::expectation_value_functional,
            "pare_threshold"_a = std::nullopt,
            "Reusable callable giving the expectation value from parameters; None keeps the exact graph");

    cls.def("expectation_value_and_gradient_functional",
            &MonomialPropagator<NumModes>::expectation_value_and_gradient_functional,
            "pare_threshold"_a = std::nullopt,
            "Reusable callable giving (expectation value, gradient) from parameters; None keeps the exact graph");

    cls.def("contract_partially",
            &MonomialPropagator<NumModes>::contract_partially,
            "parameters"_a,
            "inplace"_a,
            "Contract the graph at parameters; inplace consumes the graph and updates internal state");

    cls.def("update_initial_operator",
            &MonomialPropagator<NumModes>::update_initial_operator,
            "op_dict"_a,
            "Rewrite the initial operator from an {indices: coefficient} dict");

    cls.def_prop_rw("lower_atol",
                    &MonomialPropagator<NumModes>::lower_atol,
                    &MonomialPropagator<NumModes>::update_lower_atol,
                    "lower_atol"_a = std::nullopt,
                    "Lower absolute tolerance of the cutoff function, or None");

    cls.def_prop_rw("upper_atol",
                    &MonomialPropagator<NumModes>::upper_atol,
                    &MonomialPropagator<NumModes>::update_upper_atol,
                    "upper_atol"_a = std::nullopt,
                    "Upper absolute tolerance of the cutoff function, or None");

    cls.def_prop_rw("max_sins",
                    &MonomialPropagator<NumModes>::max_sins,
                    &MonomialPropagator<NumModes>::update_max_sins,
                    "max_sins"_a = std::nullopt,
                    "Largest sine count build_graph() creates a row with, or None for no max-sins truncation");

    cls.def("reset_sin_counts",
            &MonomialPropagator<NumModes>::reset_sin_counts,
            "Set every row's sine count to 0; a no-op without max_sins");

    cls.def_prop_rw("cutoff",
                    &MonomialPropagator<NumModes>::cutoff,
                    &MonomialPropagator<NumModes>::update_cutoff,
                    "Cutoff value the cutoff function is built from");

    cls.def_prop_rw(
        "cutoff_type",
        [](const MonomialPropagator<NumModes> &self) -> std::string {
            return cutoff_type_enum_2_str(self.cutoff_type());
        },
        [](MonomialPropagator<NumModes> &self, const std::string &cutoff_type) {
            self.update_cutoff_type(cutoff_type_str_2_enum(cutoff_type));
        },
        "Cutoff scheme: 'length' or 'support'");

    cls.def_prop_rw("basis_change",
                    &MonomialPropagator<NumModes>::basis_change,
                    &MonomialPropagator<NumModes>::update_basis_change,
                    "basis_change"_a = std::nullopt,
                    "Optional per-Majorana basis change with 2 * num_modes entries, or None");

    cls.def_prop_ro("schrodinger",
                    &MonomialPropagator<NumModes>::schrodinger,
                    "Whether the propagator uses Schrodinger picture");

    cls.def_prop_ro(
        "basis",
        [](const MonomialPropagator<NumModes> &self) -> std::string { return basis_enum_2_str(self.basis()); },
        "The operator basis: 'majorana' (default) or 'pauli'");

    cls.def(
        "evolved_operator",
        [](MonomialPropagator<NumModes> &self, const VecD &parameters, double atol) -> nb::dict {
            nb::dict py_result;
            for (const auto &[indices, coeff] : self.evolved_operator_terms(parameters, atol)) {
                nb::tuple_builder key(indices.size());
                for (const auto &i : indices) {
                    key.put(i);
                }
                py_result[key.commit()] = coeff;
            }

            if (!self.schrodinger() && std::abs(self.core_term()) >= atol) {
                py_result[nb::tuple()] = std::complex{self.core_term(), 0.0};
            }

            return py_result;
        },
        "parameters"_a,
        "atol"_a,
        "The evolved operator as a {indices: coefficient} dict, keeping terms with |coeff| >= atol");

    cls.def("evolved_operator_coefficients",
            &MonomialPropagator<NumModes>::evolved_operator_coefficients,
            "parameters"_a,
            "terms"_a,
            "Coefficients of the given index terms, in query order; terms the operator does not carry are 0");

    cls.def("evolved_operator_contains",
            &MonomialPropagator<NumModes>::evolved_operator_contains,
            "terms"_a,
            "Whether the evolved operator carries each given index term, zero coefficients included, in query order");

    cls.def("term_expectation_values",
            &MonomialPropagator<NumModes>::term_expectation_values,
            "parameters"_a,
            "terms"_a,
            "Expectation value of each given index term under the truncated evolution, in query order");

    cls.def_prop_ro("num_modes",
                    &MonomialPropagator<NumModes>::logical_num_modes,
                    "Number of modes the operator actually uses");

    cls.def_prop_ro_static(
        "storage_num_modes",
        [](nb::handle /*unused*/) { return MonomialPropagator<NumModes>::storage_num_modes; },
        "Mode width this compiled template instantiation stores");

    cls.def("size", &MonomialPropagator<NumModes>::size, "Number of monomial terms on this rank");

    cls.def("graph_size",
            &MonomialPropagator<NumModes>::graph_size,
            "(cosine-only indices, cycles) in the graph on this rank");

    cls.def("graph_layers", &MonomialPropagator<NumModes>::graph_layers, "Number of layers in the graph");
    cls.def("n_gates",
            &MonomialPropagator<NumModes>::n_gates,
            "Number of distinct gates in the graph; a multi-term gate spans several layers, so <= graph_layers()");

    cls.def_prop_rw("parameter_mapping",
                    &MonomialPropagator<NumModes>::parameter_mapping,
                    &MonomialPropagator<NumModes>::set_parameter_mapping,
                    "Variational-parameter index driving each graph layer; assigning re-wires it in place");

    cls.def(
        "operator_memory_bytes",
        [](const MonomialPropagator<NumModes> &self) { return self.operator_memory_usage().total_bytes(); },
        "Total bytes held by the operator on this rank");
    cls.def(
        "graph_memory_bytes",
        [](const MonomialPropagator<NumModes> &self) { return self.graph_memory_usage().total_bytes(); },
        "Total bytes held by the graph on this rank");

    // total_bytes() alone cannot say whether the row store or the transposed inverted index dominates.
    cls.def("operator_memory_breakdown", [](const MonomialPropagator<NumModes> &self) {
        return operator_breakdown_dict(self.operator_memory_usage());
    });

    // Summed over this rank's stores. The graph's slot arrays are indexed by the flat world (ranks x shards), so these
    // grow with T as well as with the MPI rank count.
    cls.def("graph_memory_breakdown", [](const MonomialPropagator<NumModes> &self) {
        const auto b = self.graph_memory_usage();
        return std::map<std::string, size_t>{{"layer_descriptor_bytes", b.layer_descriptor_bytes},
                                             {"layer_storage_object_bytes", b.layer_storage_object_bytes},
                                             {"cos_data_bytes", b.cos_data_bytes},
                                             {"cross_rank_bytes", b.cross_rank_bytes},
                                             {"exchange_layout_bytes", b.exchange_layout_bytes},
                                             {"row_frame_bytes", b.row_frame_bytes},
                                             {"total_bytes", b.total_bytes()},
                                             // Diagnostics, outside total_bytes().
                                             {"d_slot_record_bytes", b.slot_record_bytes},
                                             {"d_layer_cores", b.layer_cores},
                                             {"d_slot_records", b.slot_records},
                                             {"d_occupied_slots", b.occupied_slots},
                                             {"d_cross_rank_endpoints", b.cross_rank_endpoints}};
    });
}
} // namespace monoprop::bindings::detail
