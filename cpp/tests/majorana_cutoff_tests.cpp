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

// Sets are built directly in raw-bit space (Monomial::set) so the "fully paired" condition is
// unambiguous: a pair is raw bits (2k, 2k+1).

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include "monoprop/TypeAliases.h"
#include "monoprop/algebra/Algebra.h"
#include "monoprop/algebra/MajoranaAlgebra.h"
#include "monoprop/core/Monomial.h"
#include "monoprop/detail/evolution/layer_build/PartnerMerge.h"
#include "monoprop/detail/monomial_propagator/MonomialPropagatorCommon.h"

using namespace monoprop;
using cd = std::complex<double>;

namespace {

// Bit-by-bit reference for cutoff_sums(const Monomial&, size_t): sums over the active window only, mode
// m owning raw bits (active_bit_offset + 2m, active_bit_offset + 2m + 1).
template <size_t N>
auto reference_cutoff_sums(const Monomial<N> &mono, size_t logical_num_modes) -> CutoffSums {
    const size_t active_bit_offset = 2 * (N - logical_num_modes);
    size_t xor_sum = 0;
    size_t popcount_sum = 0;
    size_t or_sum = 0;
    for (size_t m = 0; m < logical_num_modes; ++m) {
        const size_t bit0 = active_bit_offset + (2 * m);
        const bool a = mono.test(bit0);
        const bool b = mono.test(bit0 + 1);
        xor_sum += static_cast<size_t>(a != b);
        popcount_sum += static_cast<size_t>(a) + static_cast<size_t>(b);
        or_sum += static_cast<size_t>(a || b);
    }
    return {xor_sum, popcount_sum, or_sum};
}

template <size_t N>
auto check_cutoff_sums_width(std::mt19937_64 &rng, size_t logical) -> void {
    std::uniform_int_distribution<size_t> bit(2 * (N - logical), (2 * N) - 1);
    for (size_t weight = 1; weight <= std::min<size_t>(2 * logical, 20); ++weight) {
        for (int rep = 0; rep < 20; ++rep) {
            Monomial<N> mono;
            for (size_t k = 0; k < weight; ++k) {
                mono.set(bit(rng));
            }
            const auto got = cutoff_sums<N>(mono, logical);
            const auto want = reference_cutoff_sums<N>(mono, logical);
            BOOST_REQUIRE_EQUAL(got.xor_sum, want.xor_sum);
            BOOST_REQUIRE_EQUAL(got.popcount_sum, want.popcount_sum);
            BOOST_REQUIRE_EQUAL(got.or_sum, want.or_sum);
            std::vector<uint16_t> pos;
            for (size_t b = mono.find_first(); b < mono.size(); b = mono.find_next(b)) {
                pos.push_back(static_cast<uint16_t>(b));
            }
            const auto from_pos = cutoff_sums_positions<N>(std::span<const uint16_t>(pos), logical);
            BOOST_REQUIRE_EQUAL(from_pos.xor_sum, want.xor_sum);
            BOOST_REQUIRE_EQUAL(from_pos.popcount_sum, want.popcount_sum);
            BOOST_REQUIRE_EQUAL(from_pos.or_sum, want.or_sum);
        }
    }
}

} // namespace

// cutoff_sums(const Monomial&, size_t) directly, differentially against a bit-by-bit reference, across
// widths spanning the single-word (with and without an active offset), multi-word-not-a-multiple-of-64,
// exactly-two-word and production-scale paths.
BOOST_AUTO_TEST_CASE(majorana_cutoff_sums_matches_bitwise_reference_across_widths) {
    std::mt19937_64 rng(0xD16E57U);
    check_cutoff_sums_width<32>(rng, 32); // W = 64, one word, no active offset
    check_cutoff_sums_width<32>(rng, 30); // W = 64, active_bit_offset = 4
    check_cutoff_sums_width<48>(rng, 45); // W = 96 -- not a multiple of 64
    check_cutoff_sums_width<64>(rng, 64); // W = 128, exactly two words
    check_cutoff_sums_width<128>(rng, 120);
    check_cutoff_sums_width<256>(rng, 250); // the production shape
    check_cutoff_sums_width<1024>(rng, 1000);
}

// Raw bits {0,1} and {4,5} are two complete pairs.
BOOST_AUTO_TEST_CASE(majorana_cutoff_paired_kept_unconditionally) {
    constexpr size_t N = 32;
    Monomial<N> paired;
    paired.set(0);
    paired.set(1);
    paired.set(4);
    paired.set(5);
    BOOST_TEST(is_paired<N>(paired));
    BOOST_TEST(length_cutoff<N>(paired, 0));
    BOOST_TEST(length_cutoff<N>(paired, 2));
    BOOST_TEST(support_cutoff<N>(paired, 0));
}

// An unpaired set of length 3 (raw bits {0,2,4}: each even bit lacks its odd partner).
BOOST_AUTO_TEST_CASE(majorana_cutoff_length_and_support_thresholds) {
    constexpr size_t N = 32;
    Monomial<N> unpaired;
    unpaired.set(0);
    unpaired.set(2);
    unpaired.set(4);
    BOOST_TEST(!is_paired<N>(unpaired));

    // length = popcount = 3; support (distinct orbitals) = 3 here.
    BOOST_TEST(length_cutoff<N>(unpaired, 3));
    BOOST_TEST(!length_cutoff<N>(unpaired, 2));
    BOOST_TEST(support_cutoff<N>(unpaired, 3));
    BOOST_TEST(!support_cutoff<N>(unpaired, 2));

    // support <= length always, so passing length implies passing support at the same cutoff.
    std::mt19937_64 rng(0x50FA11ULL);
    std::uniform_int_distribution<size_t> bit(0, 2 * N - 1);
    for (int trial = 0; trial < 400; ++trial) {
        Monomial<N> m;
        for (int k = 0; k < 5; ++k) {
            m.set(bit(rng));
        }
        for (unsigned int c : {0U, 1U, 2U, 3U}) {
            if (length_cutoff<N>(m, c)) {
                BOOST_TEST(support_cutoff<N>(m, c));
            }
        }
        BOOST_TEST(length_cutoff<N>(m, 2 * N));
        BOOST_TEST(length_cutoff<N>(m, 0) == is_paired<N>(m));
    }
}

// logical_num_modes masks off the inactive low-mode prefix, so bits there must not count against the
// active window.
BOOST_AUTO_TEST_CASE(majorana_cutoff_logical_num_modes_masks_prefix_single_word) {
    constexpr size_t N = 32;
    constexpr size_t logical = 6; // active window = raw bits [2*(32-6), 64) = [52, 64)
    Monomial<N> prefix_only;
    prefix_only.set(0); // lone unpaired bit, inside the inactive prefix

    // Active window is empty -> treated as fully paired -> kept even at cutoff 0.
    BOOST_TEST(length_cutoff<N>(prefix_only, 0, logical));
    BOOST_TEST(support_cutoff<N>(prefix_only, 0, logical));
    // Over the whole register the lone bit is unpaired and exceeds cutoff 0 -> dropped.
    BOOST_TEST(!length_cutoff<N>(prefix_only, 0, N));
    BOOST_TEST(!length_cutoff<N>(prefix_only, 0)); // whole-register overload

    Monomial<N> active_bit;
    active_bit.set(52);
    BOOST_TEST(!length_cutoff<N>(active_bit, 0, logical));
    Monomial<N> active_pair;
    active_pair.set(52);
    active_pair.set(53);
    BOOST_TEST(length_cutoff<N>(active_pair, 0, logical));
}

BOOST_AUTO_TEST_CASE(majorana_cutoff_logical_num_modes_masks_prefix_multi_word) {
    constexpr size_t N = 96;
    constexpr size_t logical = 90; // active window = raw bits [2*(96-90), 192) = [12, 192)
    Monomial<N> prefix_only;
    prefix_only.set(4); // lone unpaired bit in the inactive prefix

    BOOST_TEST(length_cutoff<N>(prefix_only, 0, logical)); // active window empty -> kept
    BOOST_TEST(!length_cutoff<N>(prefix_only, 0, N));      // whole register -> dropped
}

BOOST_AUTO_TEST_CASE(majorana_cutoff_evaluator_dispatch_and_popcount) {
    constexpr size_t N = 32;

    CutoffFn<N> length_fn = detail::LengthCutoff<N>{.cutoff = 3};
    detail::CutoffEvaluator<N> length_ev(length_fn);
    BOOST_TEST((length_ev.length_cutoff() != nullptr));
    BOOST_TEST((length_ev.support_cutoff() == nullptr));
    BOOST_REQUIRE(length_ev.max_slot_bound().has_value());
    // A length cutoff counts set bits directly, so the slot bound IS the cutoff.
    BOOST_TEST(length_ev.max_slot_bound().value() == 3U);

    CutoffFn<N> support_fn = detail::SupportCutoff<N>{.cutoff = 2};
    detail::CutoffEvaluator<N> support_ev(support_fn);
    BOOST_TEST((support_ev.length_cutoff() == nullptr));
    BOOST_TEST((support_ev.support_cutoff() != nullptr));
    // A support cutoff counts modes/qubits and each spans two slots, so the slot bound doubles.
    BOOST_TEST(support_ev.max_slot_bound().value() == 4U);

    CutoffFn<N> opaque_fn = [](const Monomial<N> &) { return true; };
    detail::CutoffEvaluator<N> opaque_ev(opaque_fn);
    BOOST_TEST((opaque_ev.length_cutoff() == nullptr));
    BOOST_TEST((opaque_ev.support_cutoff() == nullptr));
    BOOST_TEST(!opaque_ev.max_slot_bound().has_value());

    // Only the typed built-in cutoffs may run in scan workers. A stateless lambda is still opaque: the
    // evaluator cannot see what it does, and constness of the std::function says nothing about it.
    BOOST_TEST(length_ev.parallel_safe());
    BOOST_TEST(support_ev.parallel_safe());
    BOOST_TEST(!opaque_ev.parallel_safe());

    // passes_with_popcount: pc <= cutoff short-circuits to true; otherwise it equals a direct eval.
    Monomial<N> unpaired; // length 4, not paired
    unpaired.set(0);
    unpaired.set(2);
    unpaired.set(4);
    unpaired.set(6);
    BOOST_TEST(length_ev.passes_with_popcount(unpaired, 3));
    BOOST_TEST(!length_ev.passes_with_popcount(unpaired, 4));
    BOOST_TEST(length_ev.passes_with_popcount(unpaired, 4) == length_ev(unpaired));

    Monomial<N> paired; // pc>cutoff but paired -> direct eval keeps it
    paired.set(0);
    paired.set(1);
    paired.set(2);
    paired.set(3);
    BOOST_TEST(length_ev.passes_with_popcount(paired, 10));
}

// The basis-change cutoff is typed, so scan workers may run it, and it measures the rewritten monomial: none of the
// shortcuts that read the unrewritten monomial (popcount accept, positions form, slot bound) may apply to it.
BOOST_AUTO_TEST_CASE(majorana_cutoff_basis_change_evaluator) {
    constexpr size_t N = 8;
    // Jordan-Wigner table: row s is slot s times the Z string on the slots of the lower modes.
    MonomialList<N> table;
    for (size_t s = 0; s < 2 * N; ++s) {
        VecZ idx;
        for (size_t z = 0; z < s - (s % 2); ++z) {
            idx.push_back(z);
        }
        idx.push_back(s);
        table.push_back(indices_to_bitset<N>(idx));
    }
    constexpr unsigned int cutoff = 2;
    for (const auto cutoff_type : {CutoffType::Length, CutoffType::Support}) {
        BOOST_TEST_CONTEXT("support=" << (cutoff_type == CutoffType::Support)) {
            const auto fn = detail::cutoff_function_basis_change<N>(cutoff_type, cutoff, table);
            const detail::CutoffEvaluator<N> ev(fn);
            BOOST_TEST(ev.parallel_safe());
            BOOST_TEST((ev.length_cutoff() == nullptr));
            BOOST_TEST((ev.support_cutoff() == nullptr));
            BOOST_TEST(!ev.has_positions_form());
            BOOST_TEST(!ev.max_slot_bound().has_value());

            std::mt19937_64 rng(0xBA5EC4A6U);
            std::bernoulli_distribution bit(0.25);
            for (int k = 0; k < 2000; ++k) {
                Monomial<N> mono;
                for (size_t b = 0; b < 2 * N; ++b) {
                    if (bit(rng)) {
                        mono.set(b);
                    }
                }
                const auto mapped = change_basis<N>(mono, table);
                const bool expected = cutoff_type == CutoffType::Length ? length_cutoff<N>(mapped, cutoff)
                                                                        : support_cutoff<N>(mapped, cutoff);
                BOOST_TEST(ev(mono) == expected);
                BOOST_TEST(ev.passes_with_popcount(mono, mono.count()) == expected);
            }

            // A single slot passes the unrewritten popcount test but can be long after the rewrite.
            size_t trapped = 0;
            for (size_t b = 0; b < 2 * N; ++b) {
                Monomial<N> single;
                single.set(b);
                if (!ev(single)) {
                    BOOST_TEST(!ev.passes_with_popcount(single, 1));
                    ++trapped;
                }
            }
            BOOST_TEST(trapped > 0U);

            // The evaluator matches the exact type only: a wrapper around the typed cutoff stays opaque.
            const CutoffFn<N> wrapped = [fn](const Monomial<N> &mono) { return fn(mono); };
            BOOST_TEST(!detail::CutoffEvaluator<N>(wrapped).parallel_safe());
        }
    }
}

// interleave_phase (reference prefix-XOR scan) must equal the masked-parity form used on the hot path.
BOOST_AUTO_TEST_CASE(majorana_cutoff_interleave_phase_mask_cross_check) {
    auto check = [](auto tag) {
        constexpr size_t N = decltype(tag)::value;
        std::mt19937_64 rng(0xABCDEF01ULL + N);
        std::uniform_int_distribution<size_t> bit(0, 2 * N - 1);
        for (int trial = 0; trial < 500; ++trial) {
            Monomial<N> m;
            Monomial<N> g;
            for (int k = 0; k < 6; ++k) {
                m.set(bit(rng));
                g.set(bit(rng));
            }
            const int reference = interleave_phase<N>(m, g);
            const auto w = interleave_phase_mask<N>(g);
            const int masked = m.parity_and(w) ? -1 : 1;
            BOOST_TEST(reference == masked);
        }
    };
    check(std::integral_constant<size_t, 32>{}); // single word
    check(std::integral_constant<size_t, 96>{}); // multi word
}

BOOST_AUTO_TEST_CASE(majorana_cutoff_encode_decode_coeff) {
    constexpr size_t N = 32;
    Monomial<N> mono;
    mono.set(0);
    mono.set(3);
    mono.set(6);

    for (double r : {1.0, -2.5, 0.0, 7.25}) {
        const cd hermitian = decode_coeff<N>(cd(r, 0.0), mono); // r * hermitian_coefficient(mono)
        BOOST_TEST(encode_coeff<N>(hermitian, mono) == r);
    }

    // Multiply by i to break Hermiticity: the encoded value then has a nonzero imaginary part.
    const cd non_hermitian = decode_coeff<N>(cd(1.0, 0.0), mono) * cd(0.0, 1.0);
    BOOST_CHECK_THROW(encode_coeff<N>(non_hermitian, mono), std::runtime_error);
}

// max_ones counts pairs, so it saturates at logical_num_modes, not at the bit count 2*logical_num_modes.
// Over-asking must land on the same full set rather than indexing past the pair selector.
BOOST_AUTO_TEST_CASE(majorana_cutoff_paired_op_saturates_at_one_pair_per_mode) {
    constexpr size_t N = 32;
    constexpr size_t kLogical = 4;

    const auto full = generate_paired_op<N>(kLogical, kLogical);
    // Every subset of the kLogical pairs, so 2^kLogical monomials.
    BOOST_TEST(full.size() == (size_t{1} << kLogical));

    for (const size_t over : {kLogical + 1, 2 * kLogical, 2 * kLogical + 3}) {
        const auto clamped = generate_paired_op<N>(over, kLogical);
        BOOST_TEST(clamped.size() == full.size());
        for (size_t i = 0; i < full.size(); ++i) {
            BOOST_TEST(clamped[i] == full[i]);
        }
    }
}

// The emission order IS the row numbering of a Schrodinger propagator's store, so it is pinned
// literally: ascending pair count, then ascending lexicographic order of the selected modes' tuple.
BOOST_AUTO_TEST_CASE(majorana_cutoff_paired_enumeration_order_is_pinned) {
    constexpr size_t N = 32;
    constexpr size_t kLogical = 3;

    const std::vector<VecZ> want_tuples = {{}, {0}, {1}, {2}, {0, 1}, {0, 2}, {1, 2}, {0, 1, 2}};
    MonomialList<N> want;
    for (const auto &tuple : want_tuples) {
        std::vector<bool> selector(kLogical, false);
        for (const size_t mode : tuple) {
            selector[mode] = true;
        }
        want.push_back(monomial_from_selector<N>(selector, N - kLogical));
    }

    MonomialList<N> seen;
    for_each_paired_monomial<N>(kLogical, kLogical, [&](const Monomial<N> &mono) { seen.push_back(mono); });

    BOOST_REQUIRE_EQUAL(seen.size(), want.size());
    for (size_t i = 0; i < want.size(); ++i) {
        BOOST_TEST_CONTEXT("position " << i) {
            BOOST_TEST(seen[i] == want[i]);
        }
    }
}

// paired_op_size is the only input to the store reserve and to the over-wide-cutoff guard, neither of
// which may enumerate to find out. It has to agree with the walk exactly, over-ask included.
BOOST_AUTO_TEST_CASE(majorana_cutoff_paired_op_size_agrees_with_the_enumeration) {
    constexpr size_t N = 32;

    for (const size_t logical : {size_t{1}, size_t{5}, size_t{9}}) {
        for (size_t max_ones = 0; max_ones <= logical + 2; ++max_ones) {
            size_t count = 0;
            size_t previous_pairs = 0;
            std::unordered_set<Monomial<N>, MonomialHash<N>, MonomialEqual<N>> distinct;
            for_each_paired_monomial<N>(max_ones, logical, [&](const Monomial<N> &mono) {
                const size_t pairs = mono.count() / 2;
                BOOST_TEST(mono.count() % 2 == 0U);               // fully paired
                BOOST_TEST(pairs <= std::min(max_ones, logical)); // clamped in pairs, not bits
                BOOST_TEST(pairs >= previous_pairs);              // grouped by pair count, ascending
                previous_pairs = pairs;
                distinct.insert(mono);
                ++count;
            });
            BOOST_TEST_CONTEXT("logical=" << logical << " max_ones=" << max_ones) {
                BOOST_TEST(count == paired_op_size(max_ones, logical));
                BOOST_TEST(distinct.size() == count); // duplicate-free: the covering argument needs it
            }
        }
    }

    // A cutoff at the mode count admits 2^logical terms: the size must saturate, not wrap to something
    // small that the guard would then wave through.
    BOOST_TEST(paired_op_size(64, 64) == std::numeric_limits<size_t>::max());
    BOOST_TEST(paired_op_size(250, 250) == std::numeric_limits<size_t>::max());
}

// The materializing wrapper is the other tests' oracle for the walk, so it must emit exactly it.
BOOST_AUTO_TEST_CASE(majorana_cutoff_generate_paired_op_matches_the_enumeration) {
    constexpr size_t N = 32;
    constexpr size_t kLogical = 7;

    MonomialList<N> seen;
    for_each_paired_monomial<N>(4, kLogical, [&](const Monomial<N> &mono) { seen.push_back(mono); });
    const auto listed = generate_paired_op<N>(4, kLogical);

    BOOST_REQUIRE_EQUAL(listed.size(), seen.size());
    for (size_t i = 0; i < seen.size(); ++i) {
        BOOST_TEST(listed[i] == seen[i]);
    }
}

namespace {

// passes_positions agrees with passes_with_popcount on every partner, including inactive-prefix and
// fully paired cases.
template <typename Mono>
auto positions_of(const Mono &mono) -> std::vector<uint16_t> {
    std::vector<uint16_t> pos;
    for (size_t b = mono.find_first(); b < mono.size(); b = mono.find_next(b)) {
        pos.push_back(static_cast<uint16_t>(b));
    }
    return pos;
}

template <size_t N>
auto check_passes_positions(std::mt19937_64 &rng, size_t logical) -> void {
    std::uniform_int_distribution<size_t> bit(0, (2 * N) - 1);
    std::uniform_int_distribution<size_t> mode(2 * (N - logical) / 2, N - 1);
    for (const unsigned int cutoff : {2U, 4U, 6U, 10U}) {
        CutoffFn<N> length_fn = detail::LengthCutoff<N>{.cutoff = cutoff, .logical_num_modes = logical};
        CutoffFn<N> support_fn = detail::SupportCutoff<N>{.cutoff = cutoff, .logical_num_modes = logical};
        const detail::CutoffEvaluator<N> length_ev(length_fn);
        const detail::CutoffEvaluator<N> support_ev(support_fn);
        BOOST_REQUIRE(length_ev.has_positions_form());
        BOOST_REQUIRE(support_ev.has_positions_form());
        for (int rep = 0; rep < 400; ++rep) {
            Monomial<N> src;
            const size_t singles = static_cast<size_t>(rep % 14);
            for (size_t k = 0; k < singles; ++k) {
                src.set(bit(rng));
            }
            for (size_t k = 0; k < static_cast<size_t>(rep % 5); ++k) {
                const size_t m = mode(rng);
                src.set(2 * m);
                src.set((2 * m) + 1);
            }
            Monomial<N> gen;
            for (size_t k = 0; k < static_cast<size_t>(rep % 4); ++k) {
                gen.set(bit(rng));
            }
            const auto mono = src ^ gen;
            const auto src_pos = positions_of(src);
            const auto gen_pos = positions_of(gen);
            std::vector<uint16_t> pos(src_pos.size() + gen_pos.size());
            const auto merged = detail::merge_partner_positions_paired(src_pos, gen_pos, pos);
            pos.resize(merged.count);
            BOOST_REQUIRE(pos == positions_of(mono));
            BOOST_REQUIRE_EQUAL(merged.overlap, src.count_and(gen));
            const std::span<const uint16_t> ps(pos);
            BOOST_REQUIRE_EQUAL(length_ev.passes_positions(ps, merged.pairs),
                                length_ev.passes_with_popcount(mono, pos.size()));
            BOOST_REQUIRE_EQUAL(support_ev.passes_positions(ps, merged.pairs),
                                support_ev.passes_with_popcount(mono, pos.size()));
        }
    }
}

} // namespace

BOOST_AUTO_TEST_CASE(majorana_cutoff_passes_positions_matches_dense) {
    std::mt19937_64 rng(0x1F0E6U);
    check_passes_positions<32>(rng, 32);
    check_passes_positions<32>(rng, 30);
    check_passes_positions<96>(rng, 90);
    check_passes_positions<1024>(rng, 1024);
    check_passes_positions<1024>(rng, 1000);

    CutoffFn<32> opaque_fn = [](const Monomial<32> &) { return true; };
    BOOST_TEST(!detail::CutoffEvaluator<32>(opaque_fn).has_positions_form());
}

// MajoranaAlgebra's positions-form rotation sign equals the dense masked parity.
BOOST_AUTO_TEST_CASE(majorana_rotation_sign_positions_matches_dense) {
    auto check = [](auto tag) {
        constexpr size_t N = decltype(tag)::value;
        std::mt19937_64 rng(0x5E7A11ULL + N);
        std::uniform_int_distribution<size_t> bit(0, (2 * N) - 1);
        for (int trial = 0; trial < 500; ++trial) {
            Monomial<N> m;
            Monomial<N> g;
            for (int k = 0; k < 6; ++k) {
                m.set(bit(rng));
            }
            for (int k = 0; k < 1 + (trial % 4); ++k) {
                g.set(bit(rng));
            }
            std::vector<uint16_t> pos;
            for (size_t b = m.find_first(); b < m.size(); b = m.find_next(b)) {
                pos.push_back(static_cast<uint16_t>(b));
            }
            const auto ctx = MajoranaAlgebra<N>::make_gen_context(g);
            BOOST_TEST(MajoranaAlgebra<N>::rotation_sign_positions(ctx, std::span<const uint16_t>(pos))
                       == MajoranaAlgebra<N>::rotation_sign(ctx, m, m ^ g));
        }
    };
    check(std::integral_constant<size_t, 32>{});
    check(std::integral_constant<size_t, 96>{});
    check(std::integral_constant<size_t, 1024>{});
}
