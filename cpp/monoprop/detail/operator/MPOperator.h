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
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <format>
#include <print>

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "monoprop/TypeAliases.h"
#include "monoprop/Utilities.h"
#include "monoprop/core/Monomial.h"
#include "monoprop/detail/graph_encoding/MPGraphEncodingTypes.h"
#include "monoprop/detail/operator/InvertedIndex.h"
#include "monoprop/detail/operator/OperatorIndex.h"

namespace monoprop {

/*! @brief Moves the row values of a compacted RowFrame: `v[floor + k] = v[survivors[k]]`, then drops the tail.
 *
 *  `v` is indexed by row, and rows past its end are implicitly zero, so it may stop anywhere; `survivors` is
 *  ascending within [floor, ...).
 */
template <typename T>
auto compact_row_values(std::vector<T> &v, size_t floor, std::span<const TermIndex> survivors) -> void {
    if (v.size() <= floor) {
        return;
    }
    // The survivors inside `v`; the rest are implicit zeros, as are the rows they would move to.
    const size_t kept = survivors_below(survivors, v.size());
    move_survivors_down(std::span<T>(v), floor, survivors.first(kept));
    v.resize(floor + kept);
}

// Forward-declared to break an include cycle with algebra/Algebra.h.
template <size_t NumModes, typename Rows>
auto fully_paired_rows_from(size_t first, const Rows &op) -> VecZ;

template <size_t NumModes>
auto indices_to_bitset(const VecZ &arr) -> Monomial<NumModes>;

// Each binds the runtime Basis to its algebra model internally, so no basis branch is needed here.
template <size_t NumModes, typename Rows, typename Sink>
auto algebra_score_state(Basis basis,
                         const VecZ &paired_inds,
                         const VecZ &initial_state,
                         const Rows &store,
                         Sink &&sink) -> void;

template <size_t NumModes>
auto algebra_encode_coeff(Basis basis, const std::complex<double> &coeff, const Monomial<NumModes> &mono) -> double;
} // namespace monoprop

namespace monoprop::detail {

class OperatorTermNotFound : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

//! Vectors at least this large give their spare capacity back in place; smaller ones are copied down to their size.
inline constexpr size_t spare_release_bytes = size_t{256} << 10;

//! Whether release_spare_capacity() keeps a block of `capacity_bytes` in place (Linux only) rather than copying it.
[[nodiscard]] constexpr auto releases_in_place(size_t capacity_bytes) noexcept -> bool {
#ifdef __linux__
    return capacity_bytes >= spare_release_bytes;
#else
    static_cast<void>(capacity_bytes);
    return false;
#endif
}

/*!
 * \brief Give `v`'s spare capacity back to the system.
 *
 * A block for which releases_in_place() holds stays where it is, with its capacity, and the pages wholly inside its
 * spare capacity are discarded (`MADV_DONTNEED`): no copy, so no transient second block, and no freed block left in
 * the calling thread's malloc arena. Spare capacity holds no objects, and a later growth into it reads fresh zero
 * pages. Any other vector is copied down to its size (`shrink_to_fit`).
 */
template <typename T>
auto release_spare_capacity(std::vector<T> &v) -> void {
    static_assert(std::is_trivially_copyable_v<T>, "discarded spare pages must hold no objects");
#ifdef __linux__
    if (releases_in_place(v.capacity() * sizeof(T))) {
        const auto page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
        const auto first = (reinterpret_cast<std::uintptr_t>(v.data() + v.size()) + page - 1) & ~(page - 1);
        const auto last = reinterpret_cast<std::uintptr_t>(v.data() + v.capacity()) & ~(page - 1);
        if (first < last) {
            // Advisory: a refusal leaves the pages resident, which is the unreleased state, not an error.
            (void)madvise(reinterpret_cast<void *>(first), last - first, MADV_DONTNEED);
        }
        return;
    }
#endif
    v.shrink_to_fit();
}

/*!
 * \brief The bytes `v` is accounted for: its entries when its block is released in place (its spare capacity is then
 * not resident at rest; growth writes only the entries it adds), its capacity otherwise, which at rest is its size.
 */
template <typename T>
[[nodiscard]] auto accounted_bytes(const std::vector<T> &v) noexcept -> size_t {
    return (releases_in_place(v.capacity() * sizeof(T)) ? v.size() : v.capacity()) * sizeof(T);
}

template <size_t NumModes>
struct MPOperator {
    // The store is non-copyable/non-movable, so it is heap-owned by unique_ptr (keeping MPOperator
    // itself cheaply movable). Always non-null.
    std::unique_ptr<OperatorIndex<NumModes>> store{std::make_unique<OperatorIndex<NumModes>>()};
    VecD op_coeffs;
    // Only fully-paired terms score nonzero (see score_new_state_rows_), which on production models is
    // ~0.07% of the rows -- a dense vector here is 99.9% zeros. state_rows_ is strictly ascending: rows are
    // scored in ascending order and the set is only ever appended to.
    std::vector<TermIndex> state_rows_;
    VecD state_vals_;               // parallel to state_rows_; every entry is a unit phase (+-1), never 0
    size_t state_scored_rows_{0uz}; // rows [0, state_scored_rows_) have been scored into state_rows_/state_vals_
    // The dense state: empty in Heisenberg unless a caller asks dense_state() to cache one; in Schrödinger
    // it is the live coefficient vector evolution mutates in place.
    VecD state_coeffs;
    MonomialMap<NumModes> init_op_map{};
    VecZ initial_state;
    // Set once at propagator construction.
    Basis basis{Basis::Majorana};
    mutable std::optional<InvertedIndex<NumModes>> inverted_index_{std::nullopt};
    /* Rows blockwise truncation has removed (compact_block()), over the operator's life. Once nonzero, a later
     * block's rows reuse numbers that the closed blocks' layers gave to other rows, so every later stretch of layers
     * gets a row frame (RowFrame). */
    size_t retired_count_{0uz};
    /* Max-sins truncation: per row, the fewest sine factors on any path that reached it (see SinTrack).
     * Empty while the propagator has no max_sins; once set, every build layer first pads it to the store
     * with 0, so a row that predates tracking counts as unsined. */
    std::vector<uint8_t> sin_counts_;

    // Not noexcept: the store's member initializer allocates, and an allocation failure must reach the caller.
    MPOperator() = default;
    MPOperator(MPOperator &&) noexcept = default;
    MPOperator &operator=(MPOperator &&) noexcept = default;

    MPOperator(const MPOperator &other)
        : store(other.store->clone()),
          op_coeffs(other.op_coeffs),
          state_rows_(other.state_rows_),
          state_vals_(other.state_vals_),
          state_scored_rows_(other.state_scored_rows_),
          state_coeffs(other.state_coeffs),
          init_op_map(other.init_op_map),
          initial_state(other.initial_state),
          basis(other.basis),
          inverted_index_(other.inverted_index_),
          retired_count_(other.retired_count_),
          sin_counts_(other.sin_counts_) {}

    auto size() const -> size_t { return store->size(); }

    /*! @brief Closes the truncation block of rows [floor, size()): removes `retired` and moves the block's other
     * rows, `survivors`, down to floor, floor + 1, ... in order (a compacted RowFrame).
     *
     * `survivors` and `retired` partition [floor, size()), each ascending; `retired` is non-empty, `survivors` may be
     * empty. Callers retire live, unpaired rows only. A paired row scores against the reference state, so retiring
     * one would leave its last value in every later expectation value. A retired row must also carry no observable
     * weight, which holds for rows the current build created: Heisenberg only weighs rows that predate the build, and
     * Schrödinger, which contracts the observable against unpaired rows too, resolves its terms (get_operator()) only
     * once the build's gate loop is done -- by lookup, so onto the regenerated row, or none. Every row-indexed vector
     * the operator owns moves with its rows: the store and its lookup, the inverted index, op_coeffs and state_coeffs,
     * the sparse and dense state and the sine counts; a caller moves its own (compact_row_values()). A vector shorter
     * than the store keeps its implicit tail.
     */
    auto compact_block(size_t floor, std::span<const TermIndex> survivors, std::span<const TermIndex> retired) -> void {
        assert(!retired.empty() && floor + survivors.size() + retired.size() == size());
        for (const TermIndex r : retired) {
            assert(r >= op_coeffs.size() || op_coeffs[r] == 0.0);
            store->erase_row(r);
        }
        store->compact_tail(floor, survivors);
        if (inverted_index_.has_value()) {
            inverted_index_->truncate(floor);
            inverted_index_->append_rows(*store, floor, survivors.size());
        }
        compact_row_values(op_coeffs, floor, survivors);
        compact_row_values(state_coeffs, floor, survivors);
        compact_row_values(sin_counts_, floor, survivors);
        // Scored rows are paired, and a paired row is never retired: each one at or above floor survives.
        for (TermIndex &row : state_rows_) {
            if (row >= floor) {
                assert(std::ranges::binary_search(survivors, row));
                row = static_cast<TermIndex>(floor + survivors_below(survivors, row));
            }
        }
        if (state_scored_rows_ > floor) {
            state_scored_rows_ = floor + survivors_below(survivors, state_scored_rows_);
        }
        retired_count_ += retired.size();
    }

    /*! @brief Number of rows removed by compact_block() over the operator's life. */
    [[nodiscard]] auto retired_count() const -> size_t { return retired_count_; }

    /*! @brief Whether compact_block() has removed a row. */
    [[nodiscard]] auto compacted() const -> bool { return retired_count_ > 0; }

    // Does not keep the lazy inverted index in sync: appends happen during setup, before the index is
    // first materialized, so a later append just makes inverted_index() rebuild via its staleness guard.
    auto append_term(const Monomial<NumModes> &mono) -> void { store->push_back(mono); }

    // Resync the inverted index after a bulk growth of `store`, preserving has_value() ⟹ rows()==store.size().
    auto reindex_after_growth(size_t base, size_t n) -> void {
        if (inverted_index_.has_value()) {
            inverted_index_->append_rows(*store, base, n);
        }
    }

    auto inverted_index() const -> const InvertedIndex<NumModes> & {
        if (!inverted_index_.has_value() || inverted_index_->rows() != store->size()) {
            inverted_index_.emplace();
            inverted_index_->rebuild(*store);
        }
        return *inverted_index_;
    }

    // erase/clear keep bucket_count(), which init_operator_bytes reports, so drained buckets must be released.
    auto get_operator() -> const VecD & {
        if (size() == op_coeffs.size()) {
            return op_coeffs;
        }

        op_coeffs.resize(size(), 0.0);

        if (init_op_map.empty()) {
            return op_coeffs;
        }

        const auto before = init_op_map.size();
        erase_if(init_op_map, [this](const auto &kv) {
            const auto found = store->find(kv.first);
            if (found) {
                op_coeffs[*found] = kv.second;
            }
            return found.has_value();
        });
        if (init_op_map.size() != before) {
            init_op_map.rehash(0);
        }

        return op_coeffs;
    }

    struct SparseState {
        std::span<const TermIndex> rows; // strictly ascending row indices with a nonzero score
        std::span<const double> values;  // parallel to `rows`
    };

    auto sparse_state() -> SparseState {
        score_new_state_rows_();
        return SparseState{std::span<const TermIndex>(state_rows_), std::span<const double>(state_vals_)};
    }

    // Off every library path: evaluation carries the sparse form and densifies only inside the gradient's
    // reverse pass. Kept as the tests' dense oracle, and it cannot defer to EvalState::scatter_into --
    // MPFunctions.h, where EvalState lives, already includes this header.
    auto materialize_state() -> VecD {
        score_new_state_rows_();
        VecD dense(size(), 0.0);
        scatter_state_rows_from_(0, dense);
        return dense;
    }

    // Caches in state_coeffs -- the Schrödinger live vector, which evolution mutates in place, so later
    // calls only extend it and never rewrite an already-scored row, and a caller that snapshots it must
    // copy.
    auto dense_state() -> const VecD & {
        score_new_state_rows_();
        if (state_coeffs.size() == size()) {
            return state_coeffs;
        }
        const size_t cur_len = state_coeffs.size();
        state_coeffs.resize(size(), 0.0);
        scatter_state_rows_from_(cur_len, state_coeffs);
        return state_coeffs;
    }

    // The picture's live coefficients: the operator with its pending initial entries placed (Heisenberg), or the
    // dense state with its new rows scored (Schrödinger). Both extend to the store size.
    auto current_picture(bool schrodinger) -> const VecD & { return schrodinger ? dense_state() : get_operator(); }

    // Grow `coeffs` to the store size after a layer's inserts: the current picture's values for rows it lacks, then
    // zeros. When `coeffs` is the picture's own live vector, bringing the picture up to date is the whole extension
    // (a fresh Heisenberg row picks up a pending initial entry; a fresh Schrödinger row is scored).
    auto extend_from_current_picture(VecD &coeffs, bool schrodinger) -> void {
        if (coeffs.size() >= size()) {
            return;
        }
        const auto &current = current_picture(schrodinger);
        if (&coeffs == &current) {
            return;
        }
        if (coeffs.size() < current.size()) {
            coeffs.insert(coeffs.end(), current.begin() + static_cast<std::ptrdiff_t>(coeffs.size()), current.end());
        }
        coeffs.resize(size(), 0.0);
    }

    // Materialize the caches every operation expects after construction or a gate loop, releasing no capacity:
    // pending initial entries placed onto their rows, the picture's state, then the inverted index. Heisenberg warms
    // the sparse state only; densifying it here would defeat it. Schrödinger's dense vector IS the live evolved vector.
    auto warm_caches(bool schrodinger) -> void {
        (void)get_operator();
        if (schrodinger) {
            (void)dense_state();
        }
        else {
            (void)sparse_state();
        }
        (void)inverted_index();
    }

    // The coefficient and state vectors' spare capacity given back (release_spare_capacity()). Large vectors keep
    // their blocks; a small one is copied down, holding its old and new block at once. After a compaction the store and
    // the inverted index are sized for the largest block, so they give back what the live rows do not need.
    auto release_slack() -> void {
        if (compacted()) {
            store->release_slack();
            if (inverted_index_.has_value()) {
                inverted_index_->release_slack();
            }
        }
        release_spare_capacity(op_coeffs);
        release_spare_capacity(state_rows_);
        release_spare_capacity(state_vals_);
        release_spare_capacity(state_coeffs);
    }

    // The bytes release_slack() copies: every vector with spare capacity not released in place is copied whole, and a
    // compacted store and inverted index as they report.
    [[nodiscard]] auto slack_copy_bytes() const noexcept -> size_t {
        const auto copied = [](const auto &v) {
            const bool copies = v.capacity() > v.size() && !releases_in_place(v.capacity() * sizeof(v[0]));
            return copies ? v.size() * sizeof(v[0]) : 0uz;
        };
        const size_t rows =
            compacted()
                ? store->slack_copy_bytes() + (inverted_index_.has_value() ? inverted_index_->slack_copy_bytes() : 0uz)
                : 0uz;
        return rows + copied(op_coeffs) + copied(state_rows_) + copied(state_vals_) + copied(state_coeffs);
    }

    // Throws OperatorTermNotFound for the first term update_initial_operator() cannot take, changing nothing:
    // Heisenberg rejects a term that is neither pending nor an evolved-operator row (new monomials may have no graph
    // paths); Schrödinger admits every term (the state was already evolved).
    auto require_updatable_terms(const OperatorDict &op_dict, bool schrodinger) const -> void {
        if (schrodinger) {
            return;
        }
        for (const auto &k : op_dict | std::views::keys) {
            // Unchecked by design: the only caller bounds-checks against its logical_num_modes_.
            const auto mono = indices_to_bitset<NumModes>(k);
            if (!init_op_map.contains(mono) && !store->find(mono)) {
                const auto term_repr = std::format("[{}]", join_with_separator(k, ", "));
                throw OperatorTermNotFound(std::format("Operator term {} not found in the operator.", term_repr));
            }
        }
    }

    // Each term lands on its existing evolved-operator row, or in the pending map if not yet materialized.
    // Precondition: require_updatable_terms(op_dict, schrodinger) accepted the terms. Returns the supplied terms with
    // their encoded coefficients, in order.
    auto update_initial_operator(const OperatorDict &op_dict, bool schrodinger)
        -> std::pair<MonomialList<NumModes>, VecD> {
        MonomialMap<NumModes> new_op_map;
        std::pair<MonomialList<NumModes>, VecD> new_grad_op;
        VecD new_op_coeffs(size(), 0.0);

        for (const auto &[k, v] : op_dict) {
            // Unchecked by design: the only caller bounds-checks against its logical_num_modes_.
            const auto mono = indices_to_bitset<NumModes>(k);
            const auto rank_evolved_op = store->find(mono);
            const auto rank_init_op = init_op_map.find(mono);
            const auto coeff = algebra_encode_coeff<NumModes>(basis, v, mono);

            if (!schrodinger) {
                if (rank_init_op != init_op_map.end()) {
                    new_op_map[mono] = coeff;
                }
                else {
                    assert(rank_evolved_op && "term rejected by require_updatable_terms()");
                    new_op_coeffs[*rank_evolved_op] = coeff;
                }
            }
            else {
                if (rank_evolved_op) {
                    new_op_coeffs[*rank_evolved_op] = coeff;
                }
                else {
                    new_op_map[mono] = coeff;
                }
            }
            new_grad_op.first.push_back(mono);
            new_grad_op.second.push_back(coeff);
        }

        init_op_map = std::move(new_op_map);
        op_coeffs = std::move(new_op_coeffs);
        return new_grad_op;
    }

    auto score_new_state_rows_() -> void {
        if (state_scored_rows_ == size()) {
            return;
        }

        const auto paired_inds = fully_paired_rows_from<NumModes>(state_scored_rows_, *store);
        state_rows_.reserve(state_rows_.size() + paired_inds.size());
        state_vals_.reserve(state_vals_.size() + paired_inds.size());

        // The algebra picks the diagonal ⟨b|·|b⟩ phase of each fully-paired term.
        algebra_score_state<NumModes>(basis, paired_inds, initial_state, *store, [this](size_t row, double phase) {
            state_rows_.push_back(static_cast<TermIndex>(row));
            state_vals_.push_back(phase);
        });

        state_scored_rows_ = size();
    }

    // Write the scored entries with row >= first_row into `out` (sized >= size()); ascending state_rows_
    // makes the starting entry a binary search rather than a full scan.
    auto scatter_state_rows_from_(size_t first_row, VecD &out) const -> void {
        const auto first = std::ranges::lower_bound(state_rows_, static_cast<TermIndex>(first_row));
        for (auto it = first; it != state_rows_.end(); ++it) {
            out[*it] = state_vals_[static_cast<size_t>(std::distance(state_rows_.begin(), it))];
        }
    }
};

// Callers must pass pairwise-distinct, currently-absent keys: bulk_insert then skips duplicate probes and
// slot k deterministically lands at base+k. Call after any pass that reads pre-insert op state
// (op.size() must equal the returned base).
template <size_t NumModes, typename KeyAt, typename PerSlot>
inline auto insert_absent_terms(MPOperator<NumModes> &op, size_t n, KeyAt &&key_at, PerSlot &&per_slot) -> size_t {
    const size_t base = op.store->grow_rows_geometric(n);
    for (size_t k = 0; k < n; ++k) {
        per_slot(k, base);
    }
    op.store->bulk_insert(n, base, std::forward<KeyAt>(key_at));
    op.reindex_after_growth(base, n);
    return base;
}

template <typename FlatMap>
inline auto unordered_flat_map_storage_bytes(const FlatMap &map) -> size_t {
    return sizeof(FlatMap) + map.bucket_count() * (sizeof(typename FlatMap::value_type) + sizeof(unsigned char));
}

template <size_t NumModes>
struct MPOperatorMemoryBreakdown final {
    size_t operator_terms_bytes{0uz};
    size_t op_coeffs_bytes{0uz};
    size_t state_coeffs_bytes{0uz};
    size_t indexing_bytes{0uz};
    size_t init_operator_bytes{0uz};
    size_t initial_state_bytes{0uz};
    size_t inverted_index_bytes{0uz};
    // The MatchedEpochSet stamp array. Propagator-owned, so 0 unless MonomialPropagator fills it in.
    size_t matched_scratch_bytes{0uz};
    // The per-row sine counts (max-sins truncation); 0 when max_sins is unset.
    size_t sin_count_bytes{0uz};

    // Diagnostics: breakdowns of the fields above, deliberately excluded from total_bytes() so they can
    // never double-count.
    size_t inverted_index_dense_bytes{0uz};  // of inverted_index_bytes: full-height bitmap columns
    size_t inverted_index_sparse_bytes{0uz}; // of inverted_index_bytes: ascending set-row lists
    size_t inverted_index_dense_columns{0uz};
    size_t operator_terms_slack_bytes{0uz}; // of operator_terms_bytes: unused geometric-growth capacity
    // of state_coeffs_bytes: entries of the state that are not exactly 0.0
    size_t state_coeffs_nonzero{0uz};
    // Live entries behind init_operator_bytes, which is bucket_count(): bytes with no entries are dead buckets.
    size_t init_operator_entries{0uz};
    // Rows blockwise truncation has removed, over the operator's life; they occupy nothing.
    size_t retired_rows{0uz};

    auto total_bytes() const -> size_t {
        return operator_terms_bytes + op_coeffs_bytes + state_coeffs_bytes + indexing_bytes + init_operator_bytes
               + initial_state_bytes + inverted_index_bytes + matched_scratch_bytes + sin_count_bytes;
    }

    auto operator+=(const MPOperatorMemoryBreakdown &o) -> MPOperatorMemoryBreakdown & {
        operator_terms_bytes += o.operator_terms_bytes;
        op_coeffs_bytes += o.op_coeffs_bytes;
        state_coeffs_bytes += o.state_coeffs_bytes;
        indexing_bytes += o.indexing_bytes;
        init_operator_bytes += o.init_operator_bytes;
        initial_state_bytes += o.initial_state_bytes;
        inverted_index_bytes += o.inverted_index_bytes;
        matched_scratch_bytes += o.matched_scratch_bytes;
        sin_count_bytes += o.sin_count_bytes;
        retired_rows += o.retired_rows;
        inverted_index_dense_bytes += o.inverted_index_dense_bytes;
        inverted_index_sparse_bytes += o.inverted_index_sparse_bytes;
        inverted_index_dense_columns += o.inverted_index_dense_columns;
        operator_terms_slack_bytes += o.operator_terms_slack_bytes;
        state_coeffs_nonzero += o.state_coeffs_nonzero;
        init_operator_entries += o.init_operator_entries;
        return *this;
    }
};

template <size_t NumModes>
inline auto estimate_memory_usage(const MPOperator<NumModes> &op) -> MPOperatorMemoryBreakdown<NumModes> {
    MPOperatorMemoryBreakdown<NumModes> breakdown;
    breakdown.operator_terms_bytes = op.store->memory_bytes();
    breakdown.op_coeffs_bytes = accounted_bytes(op.op_coeffs);
    // Every representation of the state at once: the sparse scored set plus the dense vector.
    breakdown.state_coeffs_bytes =
        accounted_bytes(op.state_coeffs) + accounted_bytes(op.state_rows_) + accounted_bytes(op.state_vals_);
    breakdown.indexing_bytes = op.store->index_estimated_memory_bytes();
    breakdown.init_operator_bytes = unordered_flat_map_storage_bytes(op.init_op_map);
    breakdown.init_operator_entries = op.init_op_map.size();
    breakdown.initial_state_bytes = op.initial_state.capacity() * sizeof(size_t);
    if (op.inverted_index_.has_value()) {
        breakdown.inverted_index_bytes = op.inverted_index_->memory_bytes();
        const auto tiers = op.inverted_index_->tier_memory_bytes();
        breakdown.inverted_index_dense_bytes = tiers[0];
        breakdown.inverted_index_sparse_bytes = tiers[1];
        breakdown.inverted_index_dense_columns = tiers[2];
    }
    breakdown.operator_terms_slack_bytes = op.store->slack_bytes();
    breakdown.retired_rows = op.retired_count_;
    breakdown.sin_count_bytes = op.sin_counts_.capacity() * sizeof(uint8_t);
    // State phases are unit-magnitude, so at rest the scored count IS the nonzero count; a live vector needs a scan.
    breakdown.state_coeffs_nonzero =
        op.state_coeffs.empty()
            ? op.state_rows_.size()
            : static_cast<size_t>(std::ranges::count_if(op.state_coeffs, [](double c) { return c != 0.0; }));
    return breakdown;
}

} // namespace monoprop::detail
