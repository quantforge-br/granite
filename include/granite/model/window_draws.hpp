// include/granite/model/window_draws.hpp - the draws of a session's last decode window: its picks by a request's sampling, a
// row drawn again under a mask, a row's logits and log probabilities.
//
// A session leaves the rows' logits on its first card, which is current in every call, and gives the address of the first
// row that is drawn; a row's number counts from the window's first. What crosses between the cards stays the session's:
// it completes the logits before a call that reads them. A failed call of the runtime throws.
#pragma once

#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/model/adapter.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace granite::model {

class WindowDraws {
public:
    kernels::SamplerParams sampling;   ///< the last window's, its counter at the first drawn row
    int heads = 0, skipped = 0;        ///< the last window's rows with logits, and those before them

    /// Its memory by `take(bytes)`, on the first card for as long as the session lives, for windows of `rows` rows. All that a
    /// request may need is had now: a list longer than kSamplerNarrowMax sorts in the sampler's own buffers.
    template <class Take>
    void init(cudaStream_t stream, int n_vocab, int rows, Take&& take) {
        st_ = stream;
        vocab_ = n_vocab;
        const auto floats = [&](size_t n) { return static_cast<float*>(take(n * sizeof(float))); };
        const auto ints = [&](size_t n) { return static_cast<int32_t*>(take(n * sizeof(int32_t))); };
        bias_ = floats((size_t) n_vocab);
        mask_ = floats((size_t) n_vocab);
        lp_ = floats((size_t) kernels::row_logprobs_scratch_floats(rows, n_vocab) + (size_t) rows * kernels::kLogprobStride);
        picks_ = ints((size_t) rows);
        history_ = ints((size_t) rows * kMostHistory);
        if (!kernels::sampler_wide_reserve(n_vocab, stream)) throw std::runtime_error("no memory for the sampler's long lists");
    }

    /// Whether a window's picks can come from the cards' lists (sampler.hpp, sample_part): a greedy request or a narrow list,
    /// with no bias and no penalty, whose caller reads no row of logits with the picks. `sp` is then what the lists are made by.
    bool lists_ok(const DecodeRequest& r, kernels::SamplerParams& sp) const {
        if (biased_ || r.logits || (r.history && r.history_len > 0)) return false;
        sp = params(r);
        return kernels::sampler_parts_ok(sp, vocab_);
    }

    /// The last `n` of a window's `rows` rows are drawn by `r`, whose row `first` is the window's first: sets `sampling` and
    /// queues the drawn rows' histories.
    void begin(const DecodeRequest& r, int first, int rows, int n) {
        heads = n;
        skipped = rows - n;
        const int from = first + skipped;
        sampling = params(r);
        sampling.counter += (uint64_t) from;
        sampling.logit_bias = biased_ ? bias_ : nullptr;
        hist_len_ = r.history ? r.history_len : 0;
        if (hist_len_ > 0) copy(history_, r.history + (size_t) from * hist_len_, (size_t) n * hist_len_, cudaMemcpyHostToDevice);
    }
    /// Speculative sampling (sampler.hpp): a sampled request on the narrow lists that gives no seed has its drafts drawn from
    /// the drafter's own distribution, and a window of them keeps each by min(1, p / q), else draws the residual: the tokens
    /// are distributed as the model's, and more drafts are kept than where the row's own draw must be the drafter's best
    /// guess. Greedy requests, the wide lists and a request with its own seed keep the best guesses and the plain draws.
    bool draws_drafts() const {
        return !sampling.greedy && sampling.temperature > 0.0f && sampling.draw_drafts &&
               kernels::sampler_list_len(sampling.top_k, vocab_) <= kernels::kSamplerNarrowMax;
    }
    /// The drawn rows' picks by `sampling`, queued: from their logits or, when given, from their `lists`, `row_lists` a row.
    void pick(const float* logits, const int32_t* lists, int row_lists) {
        if (lists) kernels::sample_parts(lists, row_lists, heads, vocab_, sampling, picks_, st_);
        else kernels::sample_tokens(logits, heads, vocab_, hist_len_ ? history_ : nullptr, hist_len_, sampling, picks_, st_);
    }
    /// `pick`, and what `r` asks of the window to the host, queued: `last` when the window ends the request's rows.
    void draw(const DecodeRequest& r, int first, bool last, const float* logits, const int32_t* lists, int row_lists) {
        pick(logits, lists, row_lists);
        if (r.row_tokens) copy(r.row_tokens + first + skipped, picks_, (size_t) heads, cudaMemcpyDeviceToHost);
        if (last && r.next_token) copy(r.next_token, picks_ + heads - 1, 1, cudaMemcpyDeviceToHost);
        if (last && r.logits) copy(r.logits, logits + (size_t) (heads - 1) * vocab_, (size_t) vocab_, cudaMemcpyDeviceToHost);
    }
    /// The last picks, on the card.
    const int32_t* picks() const { return picks_; }

    // ModelSession's calls on the last window's rows, done when they return.
    Result set_bias(const float* src) {
        biased_ = src != nullptr;
        if (!src) return {};
        copy(bias_, src, (size_t) vocab_, cudaMemcpyHostToDevice);
        return done();
    }
    /// The row's draw again, whatever its draft was: by `src` in place of the request's bias, when given.
    Result again(const float* logits, int row, const float* src, int32_t& token) {
        if (!drawn(row, 1)) return {Status::Error, "no logits for row"};
        row -= skipped;
        kernels::SamplerParams sp = sampling;
        sp.counter += (uint64_t) row;
        sp.n_drawn = 0;
        if (src) {
            copy(mask_, src, (size_t) vocab_, cudaMemcpyHostToDevice);
            sp.logit_bias = mask_;
        }
        kernels::sample_tokens(logits + (size_t) row * vocab_, 1, vocab_, hist_len_ ? history_ + (size_t) row * hist_len_ : nullptr, hist_len_,
                               sp, picks_, st_);
        copy(&token, picks_, 1, cudaMemcpyDeviceToHost);
        return done();
    }
    /// The row's logits, which are complete: not on the stream, where work on the next window may already wait.
    Result read(const float* logits, int row, float* out) {
        if (!drawn(row, 1)) return {Status::Error, "no logits for row"};
        check(cudaMemcpy(out, logits + (size_t) (row - skipped) * vocab_, (size_t) vocab_ * sizeof(float), cudaMemcpyDeviceToHost));
        return {};
    }
    Result logprobs(const float* logits, int row, int n, const int32_t* ids, int top, float* out) {
        if (!drawn(row, n) || top < 0 || top > kernels::kLogprobMaxTop) return {Status::Error, "invalid logprob range"};
        copy(picks_, ids, (size_t) n, cudaMemcpyHostToDevice);
        float* const dest = lp_ + kernels::row_logprobs_scratch_floats(n, vocab_);
        kernels::row_logprobs(logits + (size_t) (row - skipped) * vocab_, n, vocab_, picks_, top, dest, lp_, st_);
        copy(out, dest, (size_t) n * kernels::kLogprobStride, cudaMemcpyDeviceToHost);
        return done();
    }

private:
    static kernels::SamplerParams params(const DecodeRequest& r) {
        kernels::SamplerParams sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
        if (!r.sampling) {
            sp.greedy = true;
            sp.temperature = 0;
        }
        sp.logit_bias = nullptr;
        return sp;
    }
    bool drawn(int row, int n) const { return row >= skipped && n >= 1 && row - skipped <= heads - n; }
    static void check(cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    }
    // On the stream that writes and reads the card's side.
    template <class V>
    void copy(V* to, const V* from, size_t n, cudaMemcpyKind way) { check(cudaMemcpyAsync(to, from, n * sizeof(V), way, st_)); }
    Result done() {
        check(cudaStreamSynchronize(st_));
        return {};
    }

    cudaStream_t st_ = nullptr;
    int vocab_ = 0, hist_len_ = 0;
    bool biased_ = false;
    float *bias_ = nullptr, *mask_ = nullptr, *lp_ = nullptr;
    int32_t *picks_ = nullptr, *history_ = nullptr;
};

}  // namespace granite::model
