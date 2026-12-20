// include/granite/spec/draft_policy.hpp - per verify round: the MTP's window, or a lookup (suffix) window? And for a
// drafter that states each draft's chance, how many of its drafts?
//
// The suffix drafter (prompt lookup) proposes the tokens that followed an earlier repeat of the context. Taken
// whenever it proposes more than the MTP, it lost 2-8% on ordinary text: a long lookup window costs much more to
// verify than the MTP's usual 3-4 tokens, and it is only worth that when enough of it is accepted. llama.cpp's
// lookup decoding answers the same problem with confidence thresholds on its n-gram statistics; here the policy
// learns both sides online and compares expected committed tokens per millisecond:
//
//   MTP     E = the mean tokens a window of that size has committed (EMA), at the measured cost of that size
//   lookup  E(k) = 1 + q + q^2 + ... + q^k for k <= the proposal, q = the acceptance rate of lookup drafts whose
//           match was about as long (4 buckets of match length, decayed counts), at the measured cost of k + 1
//
// and takes the lookup window only when its best E/cost beats the MTP's by `margin`. Costs are the measured round
// times: a scale that follows every round times a base per window size that follows that size's rounds (sizes not
// measured lately are inferred from the ones that were, or scaled by a prior shape), so the policy adapts to the
// machine and the context length, and the costs of sizes not taken lately move with the ones taken. It only chooses which drafts to verify: the output is unchanged.
//
// A drafter that makes all its drafts in one pass and states each one's chance of acceptance (a block drafter with a
// confidence head) lets the window be chosen after the drafts are known, from the same costs:
//
//   drafter E(t) = 1 + q(c_0) + q(c_0) q(c_1) + ... (t - 1 terms), q = the acceptance rate of drafts whose stated chance
//           was about c (decayed counts per chance bin, the stated chance as the prior), at the measured cost of t
//
// and the window is the t with the most E(t) per millisecond. A row costs what it costs on this machine (more distinct
// experts on the CPU with every row where RAM holds many), so a window grows only where its drafts pay.
//
// Such a drafter may also leave its drafts as a tree, several of them after one token, in an order whose prefixes are
// trees. A draft is then kept when the draft it follows is and it is the model's pick there:
//
//   tree    E(t) = 1 + the sum over the first t - 1 drafts of j(i), j(i) = j(the draft i follows) q(c_i)
//
// with the first draft after a token rated as a path's (it is the same guess), and the others, which are tested where
// the first may also be right, by rates of their own.
#pragma once

#include <array>

namespace granite::spec {

class DraftPolicy {
public:
    static constexpr int kMaxT = 16;
    static constexpr int kBuckets = 4;

    /// `timed` false: round times are not read, every round costs the prior shape of its size, so the picks follow the
    /// drafts' outcomes alone (the same tokens give the same windows on every run).
    explicit DraftPolicy(int max_t, double margin = 0.03, bool timed = true);

    struct Pick {
        bool lookup = false;
        int t = 1;                      // window size (1 + drafts)
    };
    /// `t_mtp`: the MTP's window; `lookup_k`: the lookup proposal's length (0 = none); `match`: its match length.
    Pick choose(int t_mtp, int lookup_k, int match) const;
    /// After the round: the window it used, the drafts accepted, and the round's time (verify + commit + draft).
    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    /// A drafter with stated chances: the window (1 + up to `n` drafts) with the most expected tokens per ms.
    /// `drawn`: the drafts are draws from the drafter's own distribution, which a window keeps by speculative sampling,
    /// and chance[i] is known before draft i is drawn. They have rates of their own (a draw is kept more often than a
    /// best guess of the same chance), and the window grows a draft at a time, draft i taken by chance[0..i] alone and
    /// the first that does not pay ending it. The window with the most tokens per ms over every size would leave a
    /// draw untested because of what was drawn after it, and the token there would not have the model's distribution.
    int window(const float* chance, int n, bool drawn = false) const;
    /// Whether window(chance, n) can hold draft `j` (from 0) when only the chances of drafts 0..j are known: the later
    /// ones are taken at the best rate a stated chance can have. False means every window of those drafts leaves draft j
    /// out, so a drafter that makes its drafts in turn can stop before it.
    bool may_verify(const float* chance, int j, int n) const;
    /// The same drafter's window against a lookup proposal of `lookup_k` tokens behind a match of `match`: the lookup
    /// window when its expected tokens per ms beat the drafter's best by the margin.
    Pick choose_window(const float* chance, int n, int lookup_k, int match) const;
    /// The same lookup proposal against any window of `t` rows that expects `rate` tokens per ms.
    Pick choose_over(int t, double rate, int lookup_k, int match) const;
    /// After such a window: the chances of its t - 1 drafts, the drafts accepted, and the round's time.
    void observe_window(const float* chance, int t, int accepted, double round_ms, bool drawn = false);
    /// The expected tokens per ms of window(chance, n, drawn).
    double window_rate(const float* chance, int n, bool drawn = false) const;
    /// The same drafter's drafts as a tree: draft i follows draft parent[i] < i (-1: the token before the drafts), and
    /// the first t - 1 are a tree for every t. The window (1 + up to `n` drafts) with the most expected tokens per ms,
    /// and with `rate` that expectation.
    int tree_window(const float* chance, const int* parent, int n, double* rate = nullptr) const;
    /// After a tree's window of t - 1 drafts: which were kept (a path from the first token), their count, the round's time.
    void observe_tree(const float* chance, const int* parent, const bool* kept, int t, int accepted, double round_ms);

    double lookup_rate(int match) const;   // current q for a match length
    double chance_rate(float chance) const;   // current q for a draft stated at `chance`
    double other_rate(float chance) const;    // current q for a tree's draft that is not the first after its token
    double drawn_rate(float chance) const;    // current q for a drawn draft whose row's best guess has `chance`
    double cost_ms(int t) const;           // measured or scaled round time of a window of t tokens

private:
    static constexpr int kChanceBins = 9;
    static constexpr int kOtherBins = 6;
    static int bucket(int match);
    static int chance_bin(float chance);
    static int other_bin(float chance);
    double best_rate() const;              // the highest q any stated chance gets
    bool unmeasured(int t) const;          // a size measured too few times, or too long ago, to trust its cost
    bool recent(int t) const;              // measured within the last rounds
    double base(int t) const;              // a size's cost relative to the scale, measured or inferred
    double base_from(int t, bool lately) const;   // t's base from the other (recent) sizes; < 0 without any
    double mtp_tokens(int t) const;
    Pick lookup_over(int t, double rate, int lookup_k, int match) const;   // the lookup window, if it beats `rate` at t
    double drafter_tokens(const float* chance, int t, bool drawn = false) const;   // expected tokens of a drafter window of t

    int max_t_;
    double margin_;
    bool timed_;
    double scale_ = 0.0;                                   // round ms = scale x base(size)
    std::array<double, kMaxT + 1> base_{}, base_n_{};      // by window size; rounds behind it
    std::array<long, kMaxT + 1> seen_{};                   // the round each size was last measured
    long round_ = 0;
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};    // tokens committed by MTP windows of that size
    std::array<double, kBuckets> ok_{}, bad_{};            // lookup drafts accepted / windows cut short, decayed
    std::array<double, kChanceBins> c_ok_{}, c_n_{};       // drafter drafts accepted / tested, by stated chance, decayed
    std::array<double, kOtherBins> o_ok_{}, o_n_{};        // the same for a tree's other drafts after a token
    std::array<double, kChanceBins> d_ok_{}, d_n_{};       // the same for drawn drafts, by their row's best chance
};

}  // namespace granite::spec
