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

#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "monoprop/TypeAliases.h"
#include "monoprop/Utilities.h"
#include "monoprop/detail/operator/RowAccess.h"

namespace monoprop {

// A Majorana/Pauli index at or past the width of the system it is being applied to.
class AlgebraIndexOutOfRange : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// A coefficient with no real encoding under the algebra model: non-Hermitian for Majorana products,
// non-real for Pauli strings.
class NonEncodableCoefficient : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Unchecked: `2 * NumModes - 1 - bit_loc` underflows for an out-of-range index and Monomial::set is
// noexcept, so the result is an out-of-bounds write. Use indices_to_bitset_checked() for user input.
template <size_t NumModes>
auto indices_to_bitset(const VecZ &arr) -> Monomial<NumModes> {
    Monomial<NumModes> bs;
    for (const auto &bit_loc : arr) {
        bs.set((2 * NumModes) - 1 - bit_loc); // MSb0 convention: index 0 maps to the top bit
    }
    return bs;
}

// The bound is the logical width (2 * logical_num_modes), not the storage width 2 * NumModes: a
// propagator over fewer modes than its instantiation must still reject indices outside its own system.
template <size_t NumModes>
auto indices_to_bitset_checked(const VecZ &arr, size_t max_index) -> Monomial<NumModes> {
    for (const auto &bit_loc : arr) {
        if (bit_loc >= max_index) {
            throw AlgebraIndexOutOfRange(
                std::format("Majorana/Pauli index {} is out of range; must be less than {}.", bit_loc, max_index));
        }
    }
    return indices_to_bitset<NumModes>(arr);
}

// O(popcount) via find_first/find_next rather than an O(NumModes) scan.
template <size_t NumModes>
auto bitset_to_indices(const Monomial<NumModes> &bs) -> VecZ {
    const auto pop = bs.count();
    VecZ indices(pop);
    size_t idx = pop;
    for (size_t pos = bs.find_first(); pos < bs.size(); pos = bs.find_next(pos)) {
        indices[--idx] = bs.size() - 1 - pos;
    }
    return indices;
}

template <size_t NumModes>
auto is_paired(const Monomial<NumModes> &mono, const Monomial<NumModes> &even_mask) -> bool {
    // Paired = each mode's even bit and its odd partner agree (both set or both clear).
    const auto even_bits_masked = mono & even_mask;
    const auto odd_bits_masked = (mono >> 1) & even_mask;
    return (even_bits_masked ^ odd_bits_masked).none();
}

template <size_t NumModes>
auto is_paired(const Monomial<NumModes> &mono) -> bool {
    const auto even_mask = even_bits<2 * NumModes, LSb0>();
    return is_paired<NumModes>(mono, even_mask);
}

template <size_t NumModes>
auto is_paired(const VecZ &mono) -> bool {
    return is_paired<NumModes>(indices_to_bitset<NumModes>(mono));
}

template <size_t NumModes, typename Rows>
auto is_fully_paired(const VecZ &inds, const Rows &op) -> VecZ {
    VecZ result;
    const auto mask = even_bits<2 * NumModes, LSb0>();
    for (const auto index : inds) {
        const auto &op_row = materialize_row<NumModes>(op, index);
        if (is_paired<NumModes>(op_row, mask)) {
            result.push_back(index);
        }
    }
    return result;
}

// Occupation mask of the initial product state: the even index 2*i of each listed mode (Majorana) or
// qubit (Pauli) that starts in state 1. Both algebras read the same mask and differ only in the phase
// they score against it (majorana_state_phase / pauli_state_phase).
template <size_t NumModes>
auto initial_state_mask(const VecZ &initial_state) -> Monomial<NumModes> {
    VecZ bits;
    bits.reserve(initial_state.size());
    for (const auto &mode : initial_state) {
        bits.push_back(2 * mode);
    }
    return indices_to_bitset<NumModes>(bits);
}

// The per-mode sums the structural cutoffs measure, over the active modes only.
struct CutoffSums {
    size_t xor_sum;      // modes with exactly one of their two Majoranas set; 0 == fully paired
    size_t popcount_sum; // Majorana operators present -- the length measure
    size_t or_sum;       // modes with either Majorana present -- the support measure (JW Pauli weight)
};

template <size_t NumModes>
[[gnu::always_inline]] inline auto cutoff_sums(const Monomial<NumModes> &mono, size_t logical_num_modes) -> CutoffSums {
    const size_t active_bit_offset = 2 * (NumModes - logical_num_modes);

    if constexpr (Monomial<NumModes>::num_words() == 1) {
        constexpr size_t num_bits = Monomial<NumModes>::size();
        constexpr uint64_t valid_mask = num_bits == 64 ? ~uint64_t{0} : ((uint64_t{1} << num_bits) - 1);
        constexpr uint64_t even_mask = even_bits<2 * NumModes, LSb0>().word(0);
        const uint64_t active_mask =
            active_bit_offset == 0 ? valid_mask : (valid_mask & ~((uint64_t{1} << active_bit_offset) - 1));
        const uint64_t active_word = mono.word(0) & active_mask;
        const uint64_t pair_mask = even_mask & active_mask;
        const uint64_t first_pair = active_word & pair_mask;
        const uint64_t second_pair = (active_word >> 1) & pair_mask;
        return {.xor_sum = static_cast<size_t>(std::popcount(first_pair ^ second_pair)),
                .popcount_sum = static_cast<size_t>(std::popcount(active_word)),
                .or_sum = static_cast<size_t>(std::popcount(first_pair | second_pair))};
    }

    const auto active_mono = logical_num_modes == NumModes ? mono : (mono >> active_bit_offset);
    const auto mask = even_bits<2 * NumModes, LSb0>();
    const auto first_pair = active_mono & mask;
    const auto second_pair = (active_mono >> 1) & mask;
    return {.xor_sum = (first_pair ^ second_pair).count(),
            .popcount_sum = active_mono.count(),
            .or_sum = (first_pair | second_pair).count()};
}

/*! @brief cutoff_sums from ascending positions. Slots below the active-mode offset are skipped. */
template <size_t NumModes, typename PosT>
[[gnu::always_inline]] inline auto cutoff_sums_positions(std::span<const PosT> pos, size_t logical_num_modes)
    -> CutoffSums {
    const size_t active_bit_offset = 2 * (NumModes - logical_num_modes);
    const size_t n = pos.size();
    size_t j = 0;
    while (j < n && static_cast<size_t>(pos[j]) < active_bit_offset) {
        ++j;
    }
    const size_t popcount = n - j;
    size_t pairs = 0;
    for (; j + 1 < n; ++j) {
        const auto p = static_cast<size_t>(pos[j]);
        pairs += static_cast<size_t>((p % 2 == 0) && static_cast<size_t>(pos[j + 1]) == p + 1);
    }
    return {.xor_sum = popcount - (2 * pairs), .popcount_sum = popcount, .or_sum = popcount - pairs};
}

/*! @brief True iff the ascending positions form (2q, 2q + 1) pairs only. */
template <typename PosT>
[[gnu::always_inline]] inline auto positions_fully_paired(std::span<const PosT> pos) -> bool {
    if (pos.size() % 2 != 0) {
        return false;
    }
    for (size_t j = 0; j < pos.size(); j += 2) {
        if (pos[j] % 2 != 0 || static_cast<size_t>(pos[j + 1]) != static_cast<size_t>(pos[j]) + 1) {
            return false;
        }
    }
    return true;
}

/*! @brief Fully paired rows in [first, op.size()), ascending. Inline rows are tested on their positions. */
template <size_t NumModes, typename Rows>
auto fully_paired_rows_from(size_t first, const Rows &op) -> VecZ {
    VecZ result;
    const auto mask = even_bits<2 * NumModes, LSb0>();
    for (size_t i = first; i < op.size(); ++i) {
        bool paired = false;
        // At one word the dense compare is cheaper.
        if constexpr (Monomial<NumModes>::num_words() > 1 && requires { op.row_positions(i).inlined(); }) {
            if (const auto row = op.row_positions(i); row.inlined()) {
                paired = positions_fully_paired(row.pos);
            }
            else {
                paired = is_paired<NumModes>(materialize_row<NumModes>(op, i), mask);
            }
        }
        else {
            paired = is_paired<NumModes>(materialize_row<NumModes>(op, i), mask);
        }
        if (paired) {
            result.push_back(i);
        }
    }
    return result;
}

// Both cutoffs below keep a fully paired monomial (xor_sum == 0) unconditionally: those are the only
// terms contributing to an expectation value against a product reference state, so bounding them by
// length or support would discard signal.

template <size_t NumModes>
auto length_cutoff(const Monomial<NumModes> &mono, unsigned int cutoff, size_t logical_num_modes) -> bool {
    const auto sums = cutoff_sums<NumModes>(mono, logical_num_modes);
    return sums.xor_sum == 0 || sums.popcount_sum <= cutoff;
}

template <size_t NumModes>
auto length_cutoff(const Monomial<NumModes> &mono, unsigned int cutoff) -> bool {
    return length_cutoff<NumModes>(mono, cutoff, NumModes);
}

template <size_t NumModes>
auto support_cutoff(const Monomial<NumModes> &mono, unsigned int cutoff, size_t logical_num_modes) -> bool {
    const auto sums = cutoff_sums<NumModes>(mono, logical_num_modes);
    return sums.xor_sum == 0 || sums.or_sum <= cutoff;
}

template <size_t NumModes>
auto support_cutoff(const Monomial<NumModes> &mono, unsigned int cutoff) -> bool {
    return support_cutoff<NumModes>(mono, cutoff, NumModes);
}

// Rewrites a monomial in another basis: each set slot pos is replaced by row 2*NumModes - pos - 1 of the table, and
// the rows are multiplied (XOR, phases dropped).
template <size_t NumModes>
auto change_basis(const Monomial<NumModes> &maj, const MonomialList<NumModes> &basis) -> Monomial<NumModes> {
    Monomial<NumModes> new_maj;

    size_t pos = maj.find_first();
    while (pos < maj.size()) {
        new_maj ^= materialize_row<NumModes>(basis, 2 * NumModes - pos - 1);
        pos = maj.find_next(pos);
    }

    return new_maj;
}

namespace detail {

template <size_t NumModes>
struct LengthCutoff {
    unsigned int cutoff = 0;
    size_t logical_num_modes = NumModes;

    auto operator()(const Monomial<NumModes> &mono) const -> bool {
        return length_cutoff<NumModes>(mono, cutoff, logical_num_modes);
    }
};

template <size_t NumModes>
struct SupportCutoff {
    unsigned int cutoff = 0;
    size_t logical_num_modes = NumModes;

    auto operator()(const Monomial<NumModes> &mono) const -> bool {
        return support_cutoff<NumModes>(mono, cutoff, logical_num_modes);
    }
};

/*!
 * \brief Length or support cutoff measured on the monomial rewritten by change_basis.
 *
 * The rewritten monomial is only measured, never stored. A monomial fully paired after the rewrite is kept, as by
 * length_cutoff and support_cutoff. CutoffEvaluator lets scan workers call this concurrently: it must stay immutable
 * after construction and read nothing outside itself (no caches, no mutable members, no outside references). Copies
 * share one read-only table.
 */
template <size_t NumModes>
class BasisChangeCutoff final {
public:
    /*!
     * \param cutoff_type Length or Support.
     * \param cutoff Largest kept length or support of the rewritten monomial.
     * \param basis The change_basis table, 2 * logical_num_modes rows.
     * \param logical_num_modes Active modes, as for LengthCutoff and SupportCutoff.
     */
    BasisChangeCutoff(CutoffType cutoff_type,
                      unsigned int cutoff,
                      MonomialList<NumModes> basis,
                      size_t logical_num_modes)
        : cutoff_type_(cutoff_type),
          cutoff_(cutoff),
          basis_(std::make_shared<const MonomialList<NumModes>>(std::move(basis))),
          logical_num_modes_(logical_num_modes) {
        assert(basis_->size() == 2 * logical_num_modes_);
    }

    auto operator()(const Monomial<NumModes> &mono) const -> bool {
        const auto mapped = change_basis<NumModes>(mono, *basis_);
        return cutoff_type_ == CutoffType::Length ? length_cutoff<NumModes>(mapped, cutoff_, logical_num_modes_)
                                                  : support_cutoff<NumModes>(mapped, cutoff_, logical_num_modes_);
    }

private:
    CutoffType cutoff_type_;
    unsigned int cutoff_;
    std::shared_ptr<const MonomialList<NumModes>> basis_;
    size_t logical_num_modes_;
};

// std::function::target, out of line on purpose: GCC cannot see that the function's manager writes
// the _Any_data scratch before target() reads it back, so inlining the read into the caller yields a
// bogus -Wmaybe-uninitialized. The lookup runs once per evaluator, never inside a scan loop.
template <typename T, typename Fn>
[[gnu::noinline]] auto cutoff_target(const Fn &cutoff_fn) -> const T * {
    return cutoff_fn.template target<T>();
}

template <size_t NumModes>
class CutoffEvaluator {
public:
    explicit CutoffEvaluator(const CutoffFn<NumModes> &cutoff_fn)
        : cutoff_fn_(cutoff_fn),
          length_cutoff_(cutoff_target<LengthCutoff<NumModes>>(cutoff_fn)),
          support_cutoff_(cutoff_target<SupportCutoff<NumModes>>(cutoff_fn)),
          basis_change_cutoff_(cutoff_target<BasisChangeCutoff<NumModes>>(cutoff_fn)) {}

    auto length_cutoff() const -> const LengthCutoff<NumModes> * { return length_cutoff_; }

    auto support_cutoff() const -> const SupportCutoff<NumModes> * { return support_cutoff_; }

    /*!
     * \brief Whether scan workers may evaluate this cutoff concurrently.
     *
     * True only when the predicate is one of the typed built-in cutoffs (LengthCutoff, SupportCutoff,
     * BasisChangeCutoff), whose evaluation reads only their own immutable fields. The match is on the exact type, so
     * a wrapper around one of them is opaque. Any other predicate is opaque, even a stateless lambda: the evaluator
     * cannot inspect it, and a const std::function says nothing about what its target does. Opaque predicates keep
     * the serial scan.
     */
    auto parallel_safe() const noexcept -> bool {
        return length_cutoff_ != nullptr || support_cutoff_ != nullptr || basis_change_cutoff_ != nullptr;
    }

    auto operator()(const Monomial<NumModes> &mono) const -> bool {
        if (length_cutoff_ != nullptr) {
            return (*length_cutoff_)(mono);
        }
        if (support_cutoff_ != nullptr) {
            return (*support_cutoff_)(mono);
        }
        if (basis_change_cutoff_ != nullptr) {
            return (*basis_change_cutoff_)(mono);
        }
        return cutoff_fn_(mono);
    }

    // Fast path when popcount(mono) is known: the predicate is `xor_sum==0 || (popcount/or_sum)<=cutoff`,
    // so popcount<=cutoff alone proves keep without reading the bitset (or_sum<=popcount makes support safe). A basis
    // change rewrites the monomial first, so its popcount proves nothing: no fast path.
    auto passes_with_popcount(const Monomial<NumModes> &mono, size_t popcount_sum) const -> bool {
        if (length_cutoff_ != nullptr) {
            if (popcount_sum <= length_cutoff_->cutoff) {
                return true;
            }
            return (*length_cutoff_)(mono);
        }
        if (support_cutoff_ != nullptr) {
            if (popcount_sum <= support_cutoff_->cutoff) {
                return true;
            }
            return (*support_cutoff_)(mono);
        }
        if (basis_change_cutoff_ != nullptr) {
            return (*basis_change_cutoff_)(mono);
        }
        return cutoff_fn_(mono);
    }

    /*! @brief True for the built-in cutoffs; a custom CutoffFn needs the dense monomial. */
    [[nodiscard]] auto has_positions_form() const -> bool {
        return length_cutoff_ != nullptr || support_cutoff_ != nullptr;
    }

    /*! @brief passes_with_popcount on ascending positions.
     *
     *  `pairs` is the number of paired modes {2m, 2m+1} in `pos`. Requires has_positions_form().
     */
    template <typename PosT>
    [[gnu::always_inline]] auto passes_positions(std::span<const PosT> pos, size_t pairs) const -> bool {
        assert(has_positions_form());
        const size_t n = pos.size();
        if (length_cutoff_ != nullptr) {
            if (n <= length_cutoff_->cutoff) {
                return true;
            }
            const auto sums = sums_from_pairs_(pos, pairs, length_cutoff_->logical_num_modes);
            return sums.xor_sum == 0 || sums.popcount_sum <= length_cutoff_->cutoff;
        }
        if (n <= support_cutoff_->cutoff) {
            return true;
        }
        const auto sums = sums_from_pairs_(pos, pairs, support_cutoff_->logical_num_modes);
        return sums.xor_sum == 0 || sums.or_sum <= support_cutoff_->cutoff;
    }

    // Upper bound on the set bits (physical slots) a surviving term can carry, so the store can size
    // its packed inline rows. A length cutoff counts set bits directly; a support cutoff counts
    // modes/qubits, each spanning two slots, hence the x2.
    auto max_slot_bound() const -> std::optional<size_t> {
        if (length_cutoff_ != nullptr) {
            return length_cutoff_->cutoff;
        }
        if (support_cutoff_ != nullptr) {
            return 2 * support_cutoff_->cutoff;
        }
        return std::nullopt;
    }

private:
    /*! @brief cutoff_sums from positions; with every mode active the pair count gives the sums directly. */
    template <typename PosT>
    [[gnu::always_inline]] static auto sums_from_pairs_(std::span<const PosT> pos,
                                                        size_t pairs,
                                                        size_t logical_num_modes) -> CutoffSums {
        if (logical_num_modes == NumModes) {
            const size_t n = pos.size();
            return {.xor_sum = n - (2 * pairs), .popcount_sum = n, .or_sum = n - pairs};
        }
        return cutoff_sums_positions<NumModes>(pos, logical_num_modes);
    }

    const CutoffFn<NumModes> &cutoff_fn_;
    const LengthCutoff<NumModes> *length_cutoff_;
    const SupportCutoff<NumModes> *support_cutoff_;
    const BasisChangeCutoff<NumModes> *basis_change_cutoff_;
};

} // namespace detail

} // namespace monoprop
