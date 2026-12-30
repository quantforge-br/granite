// tests/kernels/window_draws_parity.cpp - model::WindowDraws against direct calls of the sampler and of row_logprobs, bit for
// bit: a window's picks, a row drawn again, its logits and its log probabilities, with and without a bias, a history, rows
// before the drawn ones and the cards' lists.
#include "granite/model/window_draws.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace granite;
constexpr int NV = 9000, kRows = 8, H = 24, kFirst = 16;   // two chunks of the sampler and a part of a third

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
// On the stream whose kernels read it: a plain cudaMemcpy from pageable memory can return before the card has the bytes, and
// only its own stream waits for them.
template <class T>
void upload(T* p, const std::vector<T>& v, cudaStream_t s) {
    check(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s), "upload");
    check(cudaStreamSynchronize(s), "upload");
}
template <class T>
T* on_card(const std::vector<T>& v, cudaStream_t s) {
    T* p = nullptr;
    check(cudaMalloc(&p, v.size() * sizeof(T)), "malloc");
    upload(p, v, s);
    return p;
}
template <class T>
std::vector<T> back(const T* p, size_t n, cudaStream_t s) {
    std::vector<T> v(n);
    check(cudaStreamSynchronize(s), "sync");
    check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}
bool same(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

int bad = 0;
void expect(bool ok, const std::string& what) {
    if (ok) return;
    ++bad;
    std::printf("  %s: WRONG\n", what.c_str());
}

}  // namespace

int main() {
    cudaStream_t s = nullptr;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.0f, 3.0f);
    std::vector<float> logits((size_t) kRows * NV), bias((size_t) NV), mask((size_t) NV);
    for (float& v : logits) v = g(rng);
    for (float& v : bias) v = 0.5f * g(rng);
    for (size_t i = 0; i < mask.size(); ++i) mask[i] = i % 3 ? 0.0f : -INFINITY;
    // a request of kFirst + kRows rows, the window its last kRows; every row's own best tokens are in its history
    std::vector<int32_t> history((size_t) (kFirst + kRows) * H, -1);
    for (int t = 0; t < kRows; ++t) {
        std::vector<float> row(logits.begin() + t * NV, logits.begin() + (t + 1) * NV);
        for (int j = 0; j < H; ++j) {
            const auto best = std::max_element(row.begin(), row.end());
            history[(size_t) (kFirst + t) * H + (size_t) j] = (int32_t) (best - row.begin());
            *best = -INFINITY;
        }
    }
    float* const d_logits = on_card(logits, s);
    float* const d_bias = on_card(bias, s);
    float* const d_mask = on_card(mask, s);
    int32_t* const d_out = on_card(std::vector<int32_t>((size_t) kRows), s);
    float* const d_lp = on_card(std::vector<float>((size_t) kRows * kernels::kLogprobStride), s);
    float* const d_scratch = on_card(std::vector<float>(kernels::row_logprobs_scratch_floats(kRows, NV)), s);
    const int row_lists = kernels::sampler_part_lists(NV);
    int32_t* const d_lists = on_card(std::vector<int32_t>((size_t) kRows * row_lists * kernels::kSamplerNarrowMax * 2), s);

    std::vector<void*> taken;
    model::WindowDraws draws;
    draws.init(s, NV, kRows, [&](size_t bytes) {
        void* p = nullptr;
        check(cudaMalloc(&p, bytes), "malloc");
        taken.push_back(p);
        return p;
    });

    struct Kind { const char* name; int top_k; bool greedy; };
    int cases = 0;
    for (const Kind k : {Kind{"greedy", 20, true}, Kind{"top_k 20", 20, false}, Kind{"top_k 0", 0, false}})
        for (const bool biased : {false, true})
            for (const int heads : {kRows, 5, 1})
                for (const bool penalized : {true, false}) {   // the window without a history follows one that has it
                    ++cases;
                    const int skipped = kRows - heads;
                    const std::string name = std::string(k.name) + (biased ? ", bias" : "") + (penalized ? ", history" : "") + ", " +
                                             std::to_string(heads) + " rows";
                    kernels::SamplerParams sp;
                    sp.top_k = k.top_k;
                    sp.greedy = k.greedy;
                    sp.temperature = 1.2f;
                    sp.seed = 99;
                    sp.counter = 1000;
                    if (penalized) sp.penalty_last_n = H, sp.penalty_repeat = 1.5f, sp.penalty_present = 6.0f;
                    std::vector<int32_t> rows((size_t) (kFirst + kRows), -7);
                    std::vector<float> last((size_t) NV);
                    int32_t next = -7;
                    model::DecodeRequest r;
                    r.n_tokens = kFirst + kRows;
                    r.sampling = &sp;
                    r.row_tokens = rows.data();
                    r.next_token = &next;
                    r.logits = last.data();
                    if (penalized) r.history = history.data(), r.history_len = H;
                    expect(draws.set_bias(biased ? bias.data() : nullptr).ok(), name + ": set_bias");
                    const float* const drawn = d_logits + (size_t) skipped * NV;
                    draws.begin(r, kFirst, kRows, heads);
                    draws.draw(r, kFirst, true, drawn, nullptr, 0);
                    check(cudaStreamSynchronize(s), "window");

                    kernels::SamplerParams by = sp;
                    by.counter += (uint64_t) (kFirst + skipped);
                    by.logit_bias = biased ? d_bias : nullptr;
                    const std::vector<int32_t> own(history.begin() + (kFirst + skipped) * H, history.end());
                    int32_t* const d_hist = penalized ? on_card(own, s) : nullptr;
                    kernels::sample_tokens(drawn, heads, NV, d_hist, penalized ? H : 0, by, d_out, s);
                    const std::vector<int32_t> want = back(d_out, (size_t) heads, s);
                    expect(std::equal(want.begin(), want.end(), rows.begin() + kFirst + skipped), name + ": picks");
                    expect(std::count(rows.begin(), rows.begin() + kFirst + skipped, -7) == kFirst + skipped, name + ": rows before the drawn ones");
                    expect(next == want.back(), name + ": next_token");
                    expect(back(draws.picks(), (size_t) heads, s) == want, name + ": picks()");
                    expect(same(last.data(), logits.data() + (size_t) (kRows - 1) * NV, NV), name + ": the last row's logits");

                    for (int row = skipped; row < kRows; ++row)
                        for (const bool masked : {false, true}) {
                            kernels::SamplerParams one = by;
                            one.counter += (uint64_t) (row - skipped);
                            if (masked) one.logit_bias = d_mask;
                            kernels::sample_tokens(d_logits + (size_t) row * NV, 1, NV, d_hist ? d_hist + (size_t) (row - skipped) * H : nullptr,
                                                   penalized ? H : 0, one, d_out, s);
                            int32_t token = -7;
                            expect(draws.again(drawn, row, masked ? mask.data() : nullptr, token).ok() && token == back(d_out, 1, s)[0] &&
                                       (!masked || token % 3), name + ": row " + std::to_string(row) + (masked ? " again, masked" : " again"));
                        }
                    std::vector<float> got((size_t) NV);
                    expect(draws.read(drawn, skipped, got.data()).ok() && same(got.data(), logits.data() + (size_t) skipped * NV, NV), name + ": read");
                    upload(d_out, want, s);
                    kernels::row_logprobs(drawn, heads, NV, d_out, 8, d_lp, d_scratch, s);
                    const std::vector<float> lp = back(d_lp, (size_t) heads * kernels::kLogprobStride, s);
                    std::vector<float> mine(lp.size());
                    expect(draws.logprobs(drawn, skipped, heads, want.data(), 8, mine.data()).ok(), name + ": logprobs fails");
                    for (int t = 0; t < heads; ++t)
                        expect(same(&mine[(size_t) t * kernels::kLogprobStride], &lp[(size_t) t * kernels::kLogprobStride], 2 + 2 * 8), name + ": logprobs");

                    int32_t token = 0;
                    for (const int row : {-1, skipped - 1, kRows}) {
                        expect(draws.again(drawn, row, nullptr, token).status == model::Status::Error, name + ": again out of range");
                        expect(draws.read(drawn, row, got.data()).status == model::Status::Error, name + ": read out of range");
                        expect(draws.logprobs(drawn, row, 1, want.data(), 8, mine.data()).status == model::Status::Error, name + ": logprobs out of range");
                    }
                    expect(!draws.logprobs(drawn, skipped, heads + 1, want.data(), 8, mine.data()).ok(), name + ": more rows than the window has");
                    expect(!draws.logprobs(drawn, skipped, 0, want.data(), 8, mine.data()).ok(), name + ": no rows");
                    expect(!draws.logprobs(drawn, skipped, 1, want.data(), kernels::kLogprobMaxTop + 1, mine.data()).ok(), name + ": too many of a row's best");

                    // the same picks from the lists, where lists_ok says that a window may use them
                    kernels::SamplerParams lists_by;
                    r.logits = nullptr;
                    const bool narrow = !biased && !penalized && (k.greedy || k.top_k == 20);
                    expect(draws.lists_ok(r, lists_by) == narrow, name + ": lists_ok");
                    if (narrow) {
                        kernels::sample_part(drawn, NV, heads, NV, 0, NV, lists_by, d_lists, row_lists, 0, s);
                        std::fill(rows.begin(), rows.end(), -7);
                        draws.begin(r, kFirst, kRows, heads);
                        draws.draw(r, kFirst, true, drawn, d_lists, row_lists);
                        check(cudaStreamSynchronize(s), "window from lists");
                        expect(std::equal(want.begin(), want.end(), rows.begin() + kFirst + skipped), name + ": picks from lists");
                        r.logits = last.data();
                        expect(!draws.lists_ok(r, lists_by), name + ": lists_ok with a row read");
                    }
                    if (d_hist) cudaFree(d_hist);
                }

    // when a drafter draws its drafts
    kernels::SamplerParams sp;
    model::DecodeRequest r;
    r.n_tokens = kRows;
    const auto drafts = [&] {
        draws.begin(r, 0, kRows, kRows);
        return draws.draws_drafts();
    };
    expect(!drafts(), "draws_drafts of a request without sampling");
    r.sampling = &sp;
    expect(!drafts(), "draws_drafts of a request with a seed of its own");
    sp.draw_drafts = true;
    expect(drafts(), "draws_drafts of a sampled request");
    sp.top_k = 0;
    expect(!drafts(), "draws_drafts of a wide list");
    sp.top_k = 20, sp.temperature = 0;
    expect(!drafts(), "draws_drafts at temperature 0");

    for (void* p : taken) cudaFree(p);
    for (void* p : {(void*) d_logits, (void*) d_bias, (void*) d_mask, (void*) d_out, (void*) d_lp, (void*) d_scratch, (void*) d_lists}) cudaFree(p);
    cudaStreamDestroy(s);
    std::printf("window draws: %d windows, %d failures\n", cases, bad);
    if (bad) return 1;
    std::printf("window_draws_parity OK\n");
    return 0;
}
