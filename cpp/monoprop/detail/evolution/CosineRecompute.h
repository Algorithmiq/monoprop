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

// Recompute a layer's cosine index set from the persistent inverted index instead of a stored per-layer
// bitmap. A layer's cos = the terms anticommuting with its generator G = the per-word XOR-fold of G's
// inverted-index columns, with the odd-|G| row_parity(|M|) correction, truncated to the first
// `scaled_count` indices (the term count after that layer's own inserts, which anticommute with G too).
// In a compacted row frame (RowFrame) the index no longer holds the frame's own rows, so the fold stops at the
// frame floor (LayerTraversal::fold_limit()) and the layer's stored own-rows part (own_cos()), frozen when the frame
// closed, follows it: every index of the fold lies below the floor and every stored one at or above it, so the two
// in turn visit the set in ascending order, as the one fold over the uncompacted store did.
// A row blockwise truncation retired is only in its own block's stored own-rows parts: those layers still cos-scale
// it, and later layers never see it.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "monoprop/MPGraph.h"
#include "monoprop/algebra/Algebra.h"
#include "monoprop/detail/evolution/CosineRecomputeCallbacks.h"
#include "monoprop/detail/evolution/layer_build/Common.h"
#include "monoprop/detail/evolution/layer_build/Scan.h"
#include "monoprop/detail/operator/InvertedIndex.h"
#include "monoprop/detail/parallel/Options.h"
#include "monoprop/detail/parallel/Workshare.h"

namespace monoprop::detail {

//! Stored mask blocks (one 64-bit word each) per scale_cos_mask range: as many words as a fold block.
inline constexpr size_t cos_mask_range_blocks = kColumnBlockWords;

// Reconstruct a layer's generator Monomial from the raw words stored on its LayerCore.
template <size_t NumModes>
inline auto generator_from_words(const std::vector<uint64_t> &gw) -> Monomial<NumModes> {
    Monomial<NumModes> gen{};
    std::memcpy(gen.data(), gw.data(), gw.size() * sizeof(uint64_t));
    return gen;
}

// Fold-word parameters shared by FoldCache and LazyFold, applied per word by apply_fold_mask.
//
// Deliberately holds no pointer into the index. row_parity_ is a lazily built, mutable vector that
// append_rows resizes and an index rebuild frees, so a pointer cached here would dangle: a
// LazyFold lives inside a retained functional closure (make_cos_callbacks keeps one per graph
// layer), which outlives any number of build_graph calls. Fetch it at use time instead --
// fold_row_parity() below costs one empty() test.
struct FoldMask {
    bool g_odd = false;    // false for Pauli and for even |G|
    size_t mask_words = 0; // min(inverted index words, ceil(scaled_count/64))
    size_t last_word = 0;
    uint64_t last_mask = ~uint64_t{0};
};

template <size_t NumModes>
inline auto make_fold_mask(const InvertedIndex<NumModes> &sc,
                           const Monomial<NumModes> &gen,
                           uint64_t scaled_count,
                           Basis basis = Basis::Majorana) -> FoldMask {
    FoldMask s;
    // Pauli folds J(G) and never needs the odd-|G| parity correction (see Scan.h); Majorana applies it
    // when |G| is odd. Truncation bounds are basis-independent.
    s.g_odd = algebra_fold_needs_odd_correction<NumModes>(basis, gen);
    const size_t full = sc.words();
    s.mask_words = std::min(full, static_cast<size_t>((scaled_count + 63) / 64));
    s.last_word = (s.mask_words == 0) ? 0 : s.mask_words - 1;
    s.last_mask = (scaled_count % 64 == 0) ? ~uint64_t{0} : ((uint64_t{1} << (scaled_count % 64)) - 1);
    return s;
}

// A layer's cosine fold materialised into one buffer. Backs the pare materializer and the
// recompute-equivalence test oracle.
template <size_t NumModes>
struct FoldCache {
    std::vector<uint64_t> combined; // the generator's columns XOR-combined over [0, fold.mask_words)
    FoldMask fold;
    // Safe to hold here (unlike in FoldMask): every FoldCache is built and consumed within one call,
    // with no operator growth in between.
    const uint64_t *row_parity = nullptr;
};

// The odd-|G| row-parity words for a fold, or nullptr when the correction does not apply.
template <size_t NumModes>
inline auto fold_row_parity(const InvertedIndex<NumModes> &sc, const FoldMask &f) -> const uint64_t * {
    return f.g_odd ? sc.row_parity_words() : nullptr;
}

template <size_t NumModes>
auto make_fold_cache(const InvertedIndex<NumModes> &sc,
                     const Monomial<NumModes> &gen,
                     uint64_t scaled_count,
                     Basis basis) -> FoldCache<NumModes> {
    FoldCache<NumModes> p;
    p.fold = make_fold_mask<NumModes>(sc, gen, scaled_count, basis);
    p.row_parity = fold_row_parity<NumModes>(sc, p.fold);
    // generator_words stores the real G; re-derive the fold generator (J(G) for Pauli) as the scan did.
    const auto fold_gen = algebra_fold_generator<NumModes>(basis, gen);
    const auto gen_columns = build_even_parity_generator_columns<NumModes>(fold_gen);

    // One combine over [0, mask_words): words >= mask_words are never read, so dropping them is exact.
    p.combined.resize(p.fold.mask_words); // combine_columns_block zero-fills
    if (p.fold.mask_words != 0) {
        combine_columns_block<NumModes>(sc,
                                        {gen_columns.indices.data(), gen_columns.count},
                                        p.combined.data(),
                                        0,
                                        p.fold.mask_words);
    }
    return p;
}

// Fold-word mask for a FoldCache, matching for_each_fold_word. Callers hoist `row_parity`.
[[gnu::always_inline]] inline auto apply_fold_mask(uint64_t bits,
                                                   size_t wi,
                                                   const FoldMask &f,
                                                   const uint64_t *row_parity) -> uint64_t {
    if (f.g_odd) {
        bits ^= row_parity[wi];
    }
    if (wi == f.last_word) {
        bits &= f.last_mask;
    }
    return bits;
}

template <size_t NumModes>
[[gnu::always_inline]] inline auto fold_word(const FoldCache<NumModes> &p, size_t wi) -> uint64_t {
    return apply_fold_mask(p.combined[wi], wi, p.fold, p.row_parity);
}

// Visit each set bit of `bits` ascending, calling op(base + bit).
template <typename BitOp>
[[gnu::always_inline]] inline auto for_each_cos_index(size_t base, uint64_t bits, BitOp op) -> void {
    while (bits) {
        op(base + static_cast<size_t>(std::countr_zero(bits)));
        bits &= bits - 1;
    }
}

// Metadata to recompute a layer's cosine fold on the fly, with no per-layer cos buffer.
//
// `columns` is heap-sized to |G| (typically 2-4) rather than reusing EvenParityGeneratorColumns' fixed
// std::array<size_t, 2*NumModes>: a LazyFold is retained per graph layer, 4 KB each at NumModes=256.
template <size_t NumModes>
struct LazyFold {
    std::vector<size_t> columns;
    FoldMask fold;
};

template <size_t NumModes>
auto make_lazy_fold(const InvertedIndex<NumModes> &sc,
                    const Monomial<NumModes> &gen,
                    uint64_t scaled_count,
                    Basis basis) -> LazyFold<NumModes> {
    LazyFold<NumModes> r;
    r.fold = make_fold_mask<NumModes>(sc, gen, scaled_count, basis);
    const auto fold_gen = algebra_fold_generator<NumModes>(basis, gen);
    const auto columns = build_even_parity_generator_columns<NumModes>(fold_gen);
    r.columns.assign(columns.indices.begin(), columns.indices.begin() + columns.count);
    return r;
}

// A layer's cosine fold words, ascending, via the build scan's fold kernel.
template <size_t NumModes, typename WordOp>
[[gnu::always_inline]] inline auto for_each_lazy_fold_word(const InvertedIndex<NumModes> &sc,
                                                           const LazyFold<NumModes> &r,
                                                           WordOp &&on_word) -> void {
    for_each_fold_word<NumModes>(sc,
                                 {r.columns.data(), r.columns.size()},
                                 0,
                                 r.fold.mask_words,
                                 r.fold.last_word,
                                 r.fold.last_mask,
                                 fold_row_parity<NumModes>(sc, r.fold),
                                 on_word,
                                 [](size_t, size_t) {});
}

/*
 * A layer's cosine fold words in [wlo, whi), ascending, as for_each_fold_word() visits them (zero words skipped), for
 * the per-call kernels. A fold of one block takes the direct word sweep: the posting choice pays only across many
 * words, and for_each_fold_word()'s setup (cursors, a lower_bound per column, posting counts) dominated a small fold
 * (T = 1 tiny energies took 40 % longer per call). Both give the same words. `row_parity` is fold_row_parity(),
 * fetched by the caller; the fold block is the executing thread's own.
 */
template <size_t NumModes, typename WordOp>
inline auto for_each_cos_fold_word(const InvertedIndex<NumModes> &sc,
                                   const LazyFold<NumModes> &r,
                                   size_t wlo,
                                   size_t whi,
                                   const uint64_t *row_parity,
                                   WordOp &&on_word) -> void {
    const std::span<const size_t> columns{r.columns.data(), r.columns.size()};
    if (r.fold.mask_words <= kColumnBlockWords) {
        uint64_t *const blk = column_block_scratch().data();
        combine_columns_block<NumModes>(sc, columns, blk, wlo, whi);
        for (size_t wi = wlo; wi < whi; ++wi) {
            if (const uint64_t bits = apply_fold_mask(blk[wi - wlo], wi, r.fold, row_parity); bits != 0) {
                on_word(wi, bits);
            }
        }
        return;
    }
    for_each_fold_word<NumModes>(sc,
                                 columns,
                                 wlo,
                                 whi,
                                 r.fold.last_word,
                                 r.fold.last_mask,
                                 row_parity,
                                 on_word,
                                 [](size_t, size_t) {});
}

// Append a layer's cosine-set indices to `out`, ascending.
template <size_t NumModes>
auto cos_indices_lazy(const InvertedIndex<NumModes> &sc, const LazyFold<NumModes> &r, std::vector<TermIndex> &out)
    -> void {
    for_each_lazy_fold_word<NumModes>(sc, r, [&out](size_t wi, uint64_t bits) {
        for_each_cos_index(wi * 64, bits, [&out](size_t i) { out.push_back(static_cast<TermIndex>(i)); });
    });
}

// The number of indices cos_indices_lazy() appends: the same fold, popcounted.
template <size_t NumModes>
auto cos_count_lazy(const InvertedIndex<NumModes> &sc, const LazyFold<NumModes> &r) -> size_t {
    size_t count = 0;
    for_each_lazy_fold_word<NumModes>(sc, r, [&count](size_t /*wi*/, uint64_t bits) {
        count += static_cast<size_t>(std::popcount(bits));
    });
    return count;
}

inline auto cos_indices_mask(const CosMask &cos, std::vector<TermIndex> &out) -> void {
    for (const auto &[base, bits] : cos.blocks) {
        for_each_cos_index(base, bits, [&out](size_t i) { out.push_back(static_cast<TermIndex>(i)); });
    }
}

/*!
 * \brief Multiply every coefficient in a layer's recomputed cosine set by `cos_val`.
 *
 * Each kColumnBlockWords fold block is one logical range, so the ranges touch disjoint coefficients. A range folds
 * its own words (for_each_cos_fold_word()) with the executing thread's own scratch; no caller is inside another fold.
 *
 * \param sc       The inverted index the fold reads; must not change during the call.
 * \param r        The layer's fold recipe.
 * \param coeff    Coefficients, covering at least `r.fold.mask_words * 64` rows or the index rows.
 * \param cos_val  The factor.
 * \param options  Thread budget.
 */
template <size_t NumModes>
auto scale_cos_lazy(const InvertedIndex<NumModes> &sc,
                    const LazyFold<NumModes> &r,
                    double *coeff,
                    double cos_val,
                    parallel::Options options = {}) -> void {
    const size_t mask_words = r.fold.mask_words;
    // Fetched here, on the caller, for this call only: row_parity_words() builds its cache lazily, so it must
    // never run in a worker, and the pointer moves whenever the index grows.
    const uint64_t *const row_parity = fold_row_parity<NumModes>(sc, r.fold);
    const size_t ranges = logical_ranges(mask_words, kColumnBlockWords);
    parallel::for_blocks(ranges, options, [&](size_t range) {
        const size_t bb = range * kColumnBlockWords;
        const size_t be = std::min(bb + kColumnBlockWords, mask_words);
        for_each_cos_fold_word<NumModes>(sc, r, bb, be, row_parity, [&](size_t wi, uint64_t bits) {
            for_each_cos_index(wi * 64, bits, [&](size_t i) { coeff[i] *= cos_val; });
        });
    });
}

// Sums in ascending index order.
template <size_t NumModes>
auto accumulate_cos_lazy(const InvertedIndex<NumModes> &sc,
                         const LazyFold<NumModes> &r,
                         double *state,
                         double *ham,
                         double cos_val,
                         double sec_val) -> double {
    double loc = 0.0;
    const uint64_t *const row_parity = fold_row_parity<NumModes>(sc, r.fold);
    for_each_cos_fold_word<NumModes>(sc, r, 0, r.fold.mask_words, row_parity, [&](size_t wi, uint64_t bits) {
        for_each_cos_index(wi * 64, bits, [&](size_t i) {
            loc += state[i] * ham[i];
            ham[i] *= sec_val;
            state[i] *= cos_val;
        });
    });
    return loc;
}

/*!
 * \brief Multiply every coefficient in a stored cosine mask by `cos_val`, leaving all others untouched.
 *
 * Each cos_mask_range_blocks run of mask blocks is one logical range. CosMask blocks are ascending with
 * distinct word-aligned bases, so the ranges touch disjoint coefficients.
 *
 * \param coeff    Coefficients, covering every index in `cos`.
 * \param cos      The mask.
 * \param cos_val  The factor.
 * \param options  Thread budget.
 */
inline auto scale_cos_mask(double *coeff, const CosMask &cos, double cos_val, parallel::Options options = {}) -> void {
    const size_t n = cos.blocks.size();
    const size_t ranges = logical_ranges(n, cos_mask_range_blocks);
    parallel::for_blocks(ranges, options, [&](size_t range) {
        const size_t hi = std::min(n, (range + 1) * cos_mask_range_blocks);
        for (size_t k = range * cos_mask_range_blocks; k < hi; ++k) {
            const auto [base, bits] = cos.blocks[k];
            for_each_cos_index(base, bits, [&](size_t i) { coeff[i] *= cos_val; });
        }
    });
}
/*!
 * \brief Add `state[i] * ham[i]` over a stored mask to `loc` in ascending index order, then scale ham by `sec_val` and
 * state by `cos_val` there; returns the sum. A compacted frame's own-rows part continues its fold's sum through `loc`.
 */
inline auto accumulate_cos_mask(double *state,
                                double *ham,
                                const CosMask &cos,
                                double cos_val,
                                double sec_val,
                                double loc = 0.0) -> double {
    const size_t n = cos.blocks.size();
    for (size_t k = 0; k < n; ++k) {
        const auto [base, bits] = cos.blocks[k];
        for_each_cos_index(base, bits, [&](size_t i) {
            loc += state[i] * ham[i];
            ham[i] *= sec_val;
            state[i] *= cos_val;
        });
    }
    return loc;
}

// Fold into `c`, replacing its contents; reuses its capacity.
template <size_t NumModes>
inline auto fold_to_cos_mask_into(const FoldCache<NumModes> &p, CosMask &c) -> void {
    c.blocks.clear();
    c.total_count = 0;
    for (size_t wi = 0; wi < p.fold.mask_words; ++wi) {
        const uint64_t b = fold_word<NumModes>(p, wi);
        if (b) {
            c.blocks.emplace_back(wi * 64, b);
            c.total_count += static_cast<size_t>(std::popcount(b));
        }
    }
}

template <size_t NumModes>
inline auto fold_to_cos_mask(const FoldCache<NumModes> &p) -> CosMask {
    CosMask c;
    fold_to_cos_mask_into<NumModes>(p, c);
    return c;
}
// Cos-index count without materialising the blocks; for diagnostics (graph_size).
template <size_t NumModes>
inline auto fold_popcount(const FoldCache<NumModes> &p) -> size_t {
    size_t total = 0;
    for (size_t wi = 0; wi < p.fold.mask_words; ++wi) {
        total += static_cast<size_t>(std::popcount(fold_word<NumModes>(p, wi)));
    }
    return total;
}

template <size_t NumModes>
inline auto fold_to_indices(const FoldCache<NumModes> &p) -> VecZ {
    VecZ inds;
    for (size_t wi = 0; wi < p.fold.mask_words; ++wi) {
        for_each_cos_index(wi * 64, fold_word<NumModes>(p, wi), [&](size_t i) { inds.push_back(i); });
    }
    return inds;
}

/*!
 * \brief Append `tail`, whose indices all exceed those of `head`, to `head`. A word both hold is merged into one block.
 */
inline auto append_cos_mask(CosMask &head, const CosMask &tail) -> void {
    auto it = tail.blocks.begin();
    if (it != tail.blocks.end() && !head.blocks.empty() && head.blocks.back().first == it->first) {
        head.blocks.back().second |= it->second;
        ++it;
    }
    head.blocks.insert(head.blocks.end(), it, tail.blocks.end());
    head.total_count += tail.total_count;
}

/*!
 * \brief A layer's full cosine set (see full_cos_mask()) folded into `out`, replacing its contents and reusing its
 * capacity: a caller that folds layer after layer into one buffer allocates it once instead of once per layer.
 */
template <size_t NumModes>
auto full_cos_mask_into(const InvertedIndex<NumModes> &inverted_index,
                        const LayerTraversal &layer,
                        Basis basis,
                        CosMask &out) -> void {
    const auto gen = generator_from_words<NumModes>(layer.generator_words());
    const auto combined = make_fold_cache<NumModes>(inverted_index, gen, layer.fold_limit(), basis);
    fold_to_cos_mask_into<NumModes>(combined, out);
    if (const CosMask *own = layer.own_cos(); own != nullptr) {
        append_cos_mask(out, *own);
    }
}

/*!
 * \brief A layer's full cosine set, folded from `inverted_index` and materialized as a mask; the paring input.
 * \param inverted_index The index of the store the layer's rows belong to.
 * \param layer          The layer; its generator words, fold_limit() and own-rows part select the set.
 * \param basis          The coefficient encoding.
 */
template <size_t NumModes>
auto full_cos_mask(const InvertedIndex<NumModes> &inverted_index, const LayerTraversal &layer, Basis basis) -> CosMask {
    CosMask mask;
    full_cos_mask_into<NumModes>(inverted_index, layer, basis, mask);
    return mask;
}

/*!
 * \brief The part of a layer's cosine set at or above `floor`, in the store's current numbering: what a compacted frame
 * stores (LayerTraversal::own_cos()) before compaction removes the rows from the index. Allocated at its exact size.
 * \param inverted_index The index, still holding the layer's rows.
 * \param layer          The layer, not yet framed: its fold runs to scaled_count().
 * \param basis          The coefficient encoding.
 * \param floor          The frame floor.
 */
template <size_t NumModes>
auto own_rows_cos_mask(const InvertedIndex<NumModes> &inverted_index,
                       const LayerTraversal &layer,
                       Basis basis,
                       uint64_t floor) -> CosMask {
    const auto gen = generator_from_words<NumModes>(layer.generator_words());
    const FoldMask fold = make_fold_mask<NumModes>(inverted_index, gen, layer.scaled_count(), basis);
    const size_t wlo = static_cast<size_t>(floor / 64);
    if (wlo >= fold.mask_words) {
        return {};
    }
    const auto fold_gen = algebra_fold_generator<NumModes>(basis, gen);
    const auto gen_columns = build_even_parity_generator_columns<NumModes>(fold_gen);
    std::vector<uint64_t> words(fold.mask_words - wlo); // combine_columns_block zero-fills
    combine_columns_block<NumModes>(inverted_index,
                                    {gen_columns.indices.data(), gen_columns.count},
                                    words.data(),
                                    wlo,
                                    fold.mask_words);
    const uint64_t *const row_parity = fold_row_parity<NumModes>(inverted_index, fold);
    const uint64_t below_floor = (floor % 64 == 0) ? 0 : (uint64_t{1} << (floor % 64)) - 1;
    CosineWordBuilder builder;
    for (size_t wi = wlo; wi < fold.mask_words; ++wi) {
        uint64_t bits = apply_fold_mask(words[wi - wlo], wi, fold, row_parity);
        if (wi == wlo) {
            bits &= ~below_floor;
        }
        builder.push_word(wi * 64, bits);
    }
    CosMask out = builder.finish();
    out.blocks.shrink_to_fit();
    return out;
}

/*!
 * \brief Per-layer cosine callbacks replaying `graph` against `inverted_index`.
 *
 * A pared layer replays its stored mask (an empty stored mask replays nothing); every other layer recomputes its
 * fold from the index, then, in a compacted frame, its stored own-rows part. The scaling closure captures `options`
 * for its kernels. The closures keep raw pointers into the index and into the layers' stored masks, so they must
 * outlive neither the index nor the graph owning those layers.
 * Row parity words are fetched inside each call, never cached, since they move whenever the store grows. The result is
 * marked CosCallbacks::owner_parallel: the closures touch only this index, these layers and thread-local scratch.
 *
 * \param inverted_index The index of the store whose rows the graph's endpoints name.
 * \param graph          The replay window; its layers must outlive the callbacks.
 * \param basis          The coefficient encoding (Pauli folds the generator's J image).
 * \param options        The kernels' thread budget; serial by default.
 */
template <size_t NumModes>
auto make_cos_callbacks(const InvertedIndex<NumModes> &inverted_index,
                        const MPGraphView &graph,
                        Basis basis = Basis::Majorana,
                        parallel::Options options = {}) -> CosCallbacks {
    struct LayerCos {
        LazyFold<NumModes> recipe{};       // used iff filtered is null
        const CosMask *filtered = nullptr; // points into a pruned layer's stored cos
        const CosMask *own = nullptr;      // a compacted frame's own-rows part, after the fold
    };
    auto cache = std::make_shared<std::vector<LayerCos>>();
    cache->reserve(graph.layers());
    for (size_t i = 0; i < graph.layers(); ++i) {
        const auto &layer = graph.get_layer(i);
        LayerCos entry{.filtered = layer.pruned_cos()};
        if (entry.filtered == nullptr) {
            const auto t = layer.traversal();
            const auto gen = generator_from_words<NumModes>(t.generator_words());
            entry.recipe = make_lazy_fold<NumModes>(inverted_index, gen, t.fold_limit(), basis);
            entry.own = t.own_cos();
        }
        cache->push_back(std::move(entry));
    }

    const auto *sc = &inverted_index;
    LayerCosScale cos_scale = [cache, sc, options](size_t i, double *c, double v) {
        const auto &e = (*cache)[i];
        if (e.filtered != nullptr) {
            scale_cos_mask(c, *e.filtered, v, options);
            return;
        }
        scale_cos_lazy<NumModes>(*sc, e.recipe, c, v, options);
        if (e.own != nullptr) {
            scale_cos_mask(c, *e.own, v, options);
        }
    };
    LayerCosAccumulate cos_acc = [cache, sc](size_t i, double *s, double *h, double v, double sec) {
        const auto &e = (*cache)[i];
        if (e.filtered != nullptr) {
            return accumulate_cos_mask(s, h, *e.filtered, v, sec);
        }
        const double folded = accumulate_cos_lazy<NumModes>(*sc, e.recipe, s, h, v, sec);
        return e.own != nullptr ? accumulate_cos_mask(s, h, *e.own, v, sec, folded) : folded;
    };
    LayerCosIndices cos_inds = [cache, sc](size_t i, std::vector<TermIndex> &out) {
        const auto &e = (*cache)[i];
        if (e.filtered != nullptr) {
            cos_indices_mask(*e.filtered, out);
            return;
        }
        cos_indices_lazy<NumModes>(*sc, e.recipe, out);
        if (e.own != nullptr) {
            cos_indices_mask(*e.own, out);
        }
    };
    LayerCosCount cos_count = [cache, sc](size_t i) -> size_t {
        const auto &e = (*cache)[i];
        // A stored mask keeps its set-bit count.
        if (e.filtered != nullptr) {
            return e.filtered->total_count;
        }
        return cos_count_lazy<NumModes>(*sc, e.recipe) + (e.own != nullptr ? e.own->total_count : 0);
    };
    return {.scale = std::move(cos_scale),
            .accumulate = std::move(cos_acc),
            .indices = std::move(cos_inds),
            .count = std::move(cos_count),
            .owner_parallel = true};
}

} // namespace monoprop::detail
