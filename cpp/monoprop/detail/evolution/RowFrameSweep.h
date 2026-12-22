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

/*
 * Replay across row frames (RowFrame): moving a coefficient vector between the numbering of one frame's layers and the
 * compacted numbering every later layer uses.
 *
 * A sweep visits a graph's layers either with build time (the order they were built) or against it. Callers keep the
 * vector in the frame-local numbering of the layer being stepped, and act at each edge, where the sweep leaves one
 * frame and enters another:
 *
 * | edge                         | with build time                       | against build time                     |
 * | ---------------------------- | ------------------------------------- | -------------------------------------- |
 * | enter a frame                | inject: its rows start from the input | ungather: survivors back to their rows |
 * | leave a frame                | gather: survivors down to floor + k   | eject: survivors' values to the output |
 *
 * Input and output vectors are in the final numbering, the store's own. Rows below a frame's floor never move, and a
 * frame's rows lie in [floor, end): a frame's edge touches no other row. A working vector is sized width(): the frames'
 * rows overlap there, and a value a later frame overwrites is never read again by an earlier frame's layers, which
 * read below their own end only.
 *
 * The gradient's reverse pass un-evolves the operator against the direction of its forward sweep, which cannot recover
 * the rows a gather or eject dropped. The forward sweep saves them when it leaves a frame (FrameCheckpoints), and the
 * reverse pass puts them back when it enters the frame again. The survivors come back from where they went: around a
 * gather the later layers left them in place, around an eject they are in the forward sweep's output.
 *
 * Frame-less layers (built before their shard first compacted) precede every framed layer in build order, and their
 * rows lie below every frame floor, so they need nothing. A graph with no frames sweeps exactly as without this file.
 */

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "monoprop/MPFunctions.h"
#include "monoprop/MPGraph.h"
#include "monoprop/TypeAliases.h"

namespace monoprop::detail::frames {

//! What a sweep does at one edge: the frame it leaves and the one it enters (null for none).
struct Edge {
    const RowFrame *leave = nullptr; //!< The frame of the layer stepped before the edge.
    const RowFrame *enter = nullptr; //!< The frame of the layer stepped after it.
};

/*!
 * \brief The edges of one sweep over a graph view: step p (0 <= p < L) steps view layer p, or L - 1 - p when the sweep
 *        runs down the view, and edge p (0 <= p <= L) comes before step p.
 */
class FrameSweep {
public:
    /*!
     * \param graph      The view, copied; the layers it views must outlive the sweep.
     * \param down_view  Whether the sweep steps the view's layers from its last to its first.
     */
    FrameSweep(const MPGraphView &graph, bool down_view)
        : graph_(graph),
          down_view_(down_view),
          with_build_time_(graph.build_order() != down_view) {
        for (size_t i = 0; i < graph.layers(); ++i) {
            const RowFrame *frame = graph.get_layer(i).frame();
            if (frame == nullptr) {
                continue;
            }
            active_ = true;
            max_end_ = std::max(max_end_, static_cast<size_t>(frame->end));
            kept_end_ = std::max(kept_end_, static_cast<size_t>(frame->kept_end()));
            first_floor_ = std::min(first_floor_, static_cast<size_t>(frame->floor));
        }
    }

    //! Whether any layer is framed; otherwise every edge is empty and vectors keep their sizes.
    [[nodiscard]] auto active() const -> bool { return active_; }

    //! Whether the sweep runs with build time.
    [[nodiscard]] auto with_build_time() const -> bool { return with_build_time_; }

    //! The number of steps L.
    [[nodiscard]] auto layers() const -> size_t { return graph_.layers(); }

    /*!
     * \brief The size a working vector needs, for a store of `rows` rows.
     *
     * The frames' edges overwrite [floor, end) in each frame's own numbering, so a sweep must carry the rows past the
     * last frame around them: carried_from().
     */
    [[nodiscard]] auto width(size_t rows) const -> size_t { return std::max(rows, max_end_); }

    //! The first row, in the final numbering, past every frame. Rows from here on belong to layers the view stops
    //! short of, so no layer of the view reads or writes them. Meaningful when active().
    [[nodiscard]] auto carried_from() const -> size_t { return kept_end_; }

    //! `rows` capped at the last frame's kept_end(): no row lies past it, so a count beyond names nothing.
    [[nodiscard]] auto store_rows(size_t rows) const -> size_t { return active_ ? std::min(rows, kept_end_) : rows; }

    //! Rows below this are in no frame (the store size when none is framed).
    [[nodiscard]] auto first_floor(size_t rows) const -> size_t { return active_ ? first_floor_ : rows; }

    //! The edge before step `p`, 0 <= p <= L.
    [[nodiscard]] auto edge(size_t p) const -> Edge {
        if (!active_) {
            return {};
        }
        const size_t layers = graph_.layers();
        const RowFrame *before = p > 0 ? frame_at_(p - 1) : nullptr;
        const RowFrame *after = p < layers ? frame_at_(p) : nullptr;
        if (before == after) {
            return {};
        }
        return {.leave = before, .enter = after};
    }

private:
    //! The frame of the layer stepped `step`-th; null for none.
    [[nodiscard]] auto frame_at_(size_t step) const -> const RowFrame * {
        const size_t layer = down_view_ ? graph_.layers() - 1 - step : step;
        return graph_.get_layer(layer).frame();
    }

    MPGraphView graph_;    //!< The view swept.
    bool down_view_;       //!< Whether layers are stepped from the view's last.
    bool with_build_time_; //!< Whether layers are stepped in build order.
    bool active_ = false;  //!< Whether any layer is framed.
    size_t max_end_ = 0;   //!< The largest frame end, which width() covers.
    size_t kept_end_ = 0;  //!< The last frame's kept_end(); later rows are carried past.
    size_t first_floor_ = std::numeric_limits<size_t>::max(); //!< The lowest frame floor.
};

//! row_across(): a row whose value the reverse pass takes back when it enters the row's frame again.
inline constexpr size_t row_checkpointed = std::numeric_limits<size_t>::max();

/*!
 * \brief Where `row` of the layer the sweep stepped before `edge` is once the sweep has crossed it, or row_checkpointed
 *        when the reverse pass takes its value back (cross_reverse_edge()) before it reads it.
 *
 * With build time, those are the rows the gather dropped; against it, every row of the frame left.
 */
inline auto row_across(size_t row, const Edge &edge, bool with_build_time) -> size_t {
    if (with_build_time) {
        const RowFrame *left = edge.leave;
        if (left == nullptr || !left->compacted || row < left->floor) {
            return row;
        }
        const auto it = std::ranges::lower_bound(left->survivors, row, {}, [](TermIndex r) { return size_t{r}; });
        if (it == left->survivors.end() || size_t{*it} != row) {
            return row_checkpointed;
        }
        return static_cast<size_t>(left->floor) + static_cast<size_t>(it - left->survivors.begin());
    }
    if (edge.leave != nullptr && row >= edge.leave->floor) {
        return row_checkpointed;
    }
    const RowFrame *entered = edge.enter;
    if (entered == nullptr || !entered->compacted || row < entered->floor) {
        return row;
    }
    // The frame left starts where the frame entered keeps its last row, so `row` is one the entered frame kept.
    return entered->source(row - static_cast<size_t>(entered->floor));
}

/*!
 * \brief A frame's rows start from `in`: kept row k from `in[floor + k]`, a retired row from zero.
 * \param x     The working vector, at least frame.end long.
 * \param frame The frame entered.
 * \param in    The input, in the final numbering; rows past its end read as zero.
 */
inline auto inject(std::span<double> x, const RowFrame &frame, std::span<const double> in) -> void {
    const auto floor = static_cast<size_t>(frame.floor);
    if (frame.compacted) {
        std::fill(x.begin() + static_cast<std::ptrdiff_t>(floor),
                  x.begin() + static_cast<std::ptrdiff_t>(frame.end),
                  0.0);
    }
    const auto kept = static_cast<size_t>(frame.kept_end() - frame.floor);
    for (size_t k = 0; k < kept; ++k) {
        x[frame.source(k)] = floor + k < in.size() ? in[floor + k] : 0.0;
    }
}

/*!
 * \brief Kept row k moves down to floor + k. Rows from the new frame end on hold stale values the next frame's edge
 *        overwrites.
 */
template <typename T>
auto gather(std::span<T> x, const RowFrame &frame) -> void {
    if (frame.compacted) {
        move_survivors_down(x, static_cast<size_t>(frame.floor), frame.survivors);
    }
}

/*!
 * \brief Kept row k moves back up from floor + k to its row in the frame; the j-th retired row (ascending) takes
 *        `fill[j]`, or zero when `fill` is empty.
 */
template <typename T>
auto ungather(std::span<T> x, const RowFrame &frame, std::span<const T> fill = {}) -> void {
    if (!frame.compacted) {
        return;
    }
    const auto floor = static_cast<size_t>(frame.floor);
    const auto end = static_cast<size_t>(frame.end);
    const auto &survivors = frame.survivors;
    // Descending, one pass: with k survivors below row r, every source still to be read, floor + j for j < k, lies
    // below r. A retired row r is retired row (r - floor - k).
    size_t k = survivors.size();
    for (size_t r = end; r-- > floor;) {
        if (k > 0 && survivors[k - 1] == r) {
            --k;
            x[r] = x[floor + k];
        }
        else {
            x[r] = fill.empty() ? T{} : fill[r - floor - k];
        }
    }
}

/*!
 * \brief Each kept row's value goes to its final row of `out`: kept row k (frame row source(k)) to `out[floor + k]`.
 */
inline auto eject(std::span<const double> x, const RowFrame &frame, std::span<double> out) -> void {
    const auto floor = static_cast<size_t>(frame.floor);
    const size_t kept = static_cast<size_t>(frame.kept_end() - frame.floor);
    for (size_t k = 0; k < kept && floor + k < out.size(); ++k) {
        out[floor + k] = x[frame.source(k)];
    }
}

/*!
 * \brief The retired rows of the compacted frames a forward sweep left, saved for its reverse pass, which takes them
 *        back last first. An identity frame retires none and is not saved.
 */
struct FrameCheckpoints {
    VecD values;               //!< Saved rows, frame after frame.
    std::vector<size_t> marks; //!< Where each saved frame begins in `values`.

    //! Empty, keeping capacity.
    auto clear() -> void {
        values.clear();
        marks.clear();
    }

    //! Save `x` over the retired rows of `frame`, a compacted one, ascending.
    auto push(std::span<const double> x, const RowFrame &frame) -> void {
        marks.push_back(values.size());
        size_t next = 0;
        for (auto r = static_cast<size_t>(frame.floor); r < frame.end; ++r) {
            if (next < frame.survivors.size() && frame.survivors[next] == r) {
                ++next;
                continue;
            }
            values.push_back(x[r]);
        }
    }

    //! The last saved frame's rows; valid until the next push().
    [[nodiscard]] auto top() const -> std::span<const double> {
        return std::span<const double>(values).subspan(marks.back());
    }

    //! Drop the last saved frame.
    auto pop() -> void {
        values.resize(marks.back());
        marks.pop_back();
    }
};

/*!
 * \brief One edge of a plain sweep of `x`, the vector being evolved, from `in`.
 * \param x      The working vector, width() long.
 * \param in     The sweep's input, in the final numbering.
 * \param out    Against build time: the output in the final numbering, which ejected rows are written to.
 * \param saved  If not null, the retired rows of the frames left are saved for a reverse pass.
 */
inline auto cross_edge(std::span<double> x,
                       const Edge &edge,
                       bool with_build_time,
                       std::span<const double> in,
                       std::span<double> out,
                       FrameCheckpoints *saved = nullptr) -> void {
    if (edge.leave != nullptr) {
        if (saved != nullptr && edge.leave->compacted) {
            saved->push(x, *edge.leave);
        }
        if (with_build_time) {
            gather<double>(x, *edge.leave);
        }
        else {
            eject(x, *edge.leave, out);
        }
    }
    if (edge.enter != nullptr) {
        if (with_build_time) {
            inject(x, *edge.enter, in);
        }
        else {
            ungather<double>(x, *edge.enter);
        }
    }
}

/*!
 * \brief One edge of the gradient's reverse pass, which runs against its forward sweep: `op` is un-evolved, `state`
 *        evolved, and `saved` holds what the forward sweep saved.
 * \param forward_with_build_time Whether the forward sweep ran with build time.
 * \param op_out                  Against build time: the forward sweep's output, at least kept_end() long for every
 *                                frame. Each final row is written once, so it still holds what the ejects left.
 * \param state_in                The reverse pass's state input, in the final numbering; read only when the forward
 *                                sweep ran against build time.
 */
inline auto cross_reverse_edge(std::span<double> op,
                               std::span<double> state,
                               const Edge &edge,
                               bool forward_with_build_time,
                               std::span<const double> op_out,
                               const EvalState &state_in,
                               FrameCheckpoints &saved) -> void {
    if (forward_with_build_time) {
        // Against build time: leaving a frame at its start needs nothing; entering one at its end undoes the gather.
        if (edge.enter != nullptr) {
            if (edge.enter->compacted) {
                ungather<double>(op, *edge.enter, saved.top());
                saved.pop();
            }
            ungather<double>(state, *edge.enter);
        }
        return;
    }
    // With build time: leaving a frame at its end gathers; entering one at its start takes the kept rows from the final
    // numbering and moves them up to their places in the frame.
    if (edge.leave != nullptr) {
        gather<double>(op, *edge.leave);
        gather<double>(state, *edge.leave);
    }
    if (edge.enter != nullptr) {
        const RowFrame &entered = *edge.enter;
        const auto floor = static_cast<size_t>(entered.floor);
        const auto kept = static_cast<size_t>(entered.kept_end()) - floor;
        std::ranges::copy(op_out.subspan(floor, kept), op.subspan(floor).begin());
        state_in.read_rows(floor, state.subspan(floor, kept));
        if (entered.compacted) {
            ungather<double>(op, entered, saved.top());
            saved.pop();
        }
        ungather<double>(state, entered);
    }
}

/*!
 * \brief After a plain sweep: with build time `x` is in the final numbering and is cut to `rows`; against it the rows
 * in no frame are copied from `x` to `out`, which then holds the whole result.
 */
inline auto finish_sweep(VecD &x, const FrameSweep &sweep, size_t rows, std::span<double> out) -> void {
    if (!sweep.active()) {
        return;
    }
    if (sweep.with_build_time()) {
        x.resize(rows);
        return;
    }
    const size_t unframed = std::min(sweep.first_floor(rows), out.size());
    std::copy_n(x.begin(), unframed, out.begin());
}

/*!
 * \brief Copy the rows of a store of `rows` rows past the view's last frame (FrameSweep::carried_from()) from `from`
 *        to `to`, both in the final numbering. A sweep carries them around its edges, which reuse their places.
 */
inline auto carry_past_frames(const FrameSweep &sweep, size_t rows, std::span<const double> from, std::span<double> to)
    -> void {
    for (size_t r = sweep.carried_from(); r < rows; ++r) {
        to[r] = from[r];
    }
}

/*!
 * \brief One sweep of a working vector across its frames' edges, with the buffers it keeps between sweeps: a caller
 *        holding it across calls reuses their capacity.
 *
 * begin() sizes the vector; cross(p) crosses edge p, before step p and once more after the last step (p = L). Then
 * result() is the swept vector in the final numbering, and take_result() moves it into the working vector at its own
 * length. A sweep begun with `save` (the gradient's forward pass) also saves the rows its frames retire, and leaves the
 * working vector at its width for the reverse pass, which begin_reverse() and cross_reverse() take back across the
 * same edges; the reverse pass reads result(), so it must not change in between. With no frames every call leaves the
 * vectors as they are.
 *
 * A view may stop short of the graph's last frame. The input's rows past the view's own (FrameSweep::carried_from())
 * then go to the result unchanged, as they do where no layer is framed.
 */
class SweepState {
public:
    /*!
     * \param frames The sweep's edges.
     * \param x      The working vector, a copy of `in`; resized to the frames' width.
     * \param in     The sweep's input, in the final numbering; must outlive the sweep. Only inject reads it, and only
     *               with build time.
     * \param save   Whether to save the frames' retired rows, for a reverse pass.
     */
    auto begin(const FrameSweep &frames, VecD &x, std::span<const double> in, bool save) -> void {
        frames_.emplace(frames);
        in_ = in;
        rows_ = x.size();
        save_ = save;
        saved_.clear();
        if (frames.active()) {
            // Every frame's kept rows fit, also past a short input's end: the reverse pass reads them back.
            out_.assign(frames.with_build_time() ? 0 : std::max(rows_, frames.carried_from()), 0.0);
            if (!frames.with_build_time()) {
                carry_past_frames(frames, rows_, x, out_);
            }
            x.resize(frames.width(rows_), 0.0);
        }
    }

    //! The sweep's edges; valid after begin().
    [[nodiscard]] auto frames() const -> const FrameSweep & { return *frames_; }

    //! Cross edge `p` (0 <= p <= L) of `x`, the working vector; returns the edge crossed.
    auto cross(VecD &x, size_t p) -> Edge {
        const FrameSweep &frames = *frames_;
        if (!frames.active()) {
            return {};
        }
        const Edge edge = frames.edge(p);
        cross_edge(x, edge, frames.with_build_time(), in_, out_, save_ ? &saved_ : nullptr);
        if (p == frames.layers()) {
            if (frames.with_build_time()) {
                carry_past_frames(frames, rows_, in_, x);
            }
            else {
                finish_sweep(x, frames, rows_, out_);
            }
        }
        return edge;
    }

    //! After cross(L): the swept vector in the final numbering, `x` or, against build time, the sweep's output. It may
    //! be longer than the input.
    [[nodiscard]] auto result(const VecD &x) const -> const VecD & { return ejects() ? out_ : x; }

    //! After cross(L): `x` becomes result(), at its own length.
    auto take_result(VecD &x) -> void {
        if (ejects()) {
            std::swap(x, out_);
        }
        if (frames_->active()) {
            x.resize(rows_);
        }
    }

    /*!
     * \brief Start the reverse pass.
     * \param state    The working state, a dense copy of `state_in`; resized to the frames' width.
     * \param state_in The reverse pass's state input, in the final numbering; must outlive the reverse pass.
     */
    auto begin_reverse(VecD &state, const EvalState &state_in) -> void {
        if (!frames_->active()) {
            return;
        }
        state_in_ = &state_in;
        state.resize(frames_->width(state.size()), 0.0);
    }

    /*!
     * \brief Cross the reverse pass's edge `j` (0 <= j < L), before its step j, which undoes forward step L - 1 - j:
     *        forward edge L - j backwards.
     */
    auto cross_reverse(VecD &op, VecD &state, size_t j) -> void {
        const FrameSweep &frames = *frames_;
        if (!frames.active()) {
            return;
        }
        const Edge forward = frames.edge(frames.layers() - j);
        cross_reverse_edge(op,
                           state,
                           {.leave = forward.enter, .enter = forward.leave},
                           frames.with_build_time(),
                           out_,
                           *state_in_,
                           saved_);
    }

private:
    [[nodiscard]] auto ejects() const -> bool { return frames_->active() && !frames_->with_build_time(); }

    std::optional<FrameSweep> frames_;    //!< The sweep's edges, set by begin().
    std::span<const double> in_;          //!< The sweep's input, in the final numbering; read only by inject.
    size_t rows_ = 0;                     //!< The store's rows, the length of the input and the result.
    bool save_ = false;                   //!< Whether the forward sweep saves its frames' retired rows.
    VecD out_;                            //!< Against build time: the result, in the final numbering.
    FrameCheckpoints saved_;              //!< The retired rows of the frames left, for the reverse pass.
    const EvalState *state_in_ = nullptr; //!< The reverse pass's state input, set by begin_reverse().
};

/*!
 * \brief A plain sweep of `coeffs` over `graph`: `step(coeffs, p)` steps the sweep's p-th layer (view layer p, or
 *        L - 1 - p with `down_view`), with every frame edge crossed in between. `coeffs` comes in and goes out in the
 *        final numbering, at its own length; a graph with no frames is stepped as is.
 *
 * The view may stop short of the graph's last frame: the input's rows past the view's own then come back unchanged,
 * as they do where no layer is framed.
 */
template <class Step>
auto sweep(VecD coeffs, const MPGraphView &graph, bool down_view, Step &&step) -> VecD {
    const size_t layers = graph.layers();
    const FrameSweep frames(graph, down_view);
    // Only inject reads the input, and only with build time.
    const VecD in = frames.active() && frames.with_build_time() ? coeffs : VecD{};
    SweepState state;
    state.begin(frames, coeffs, in, false);
    for (size_t p = 0; p < layers; ++p) {
        state.cross(coeffs, p);
        step(coeffs, p);
    }
    state.cross(coeffs, layers);
    state.take_result(coeffs);
    return coeffs;
}

} // namespace monoprop::detail::frames
