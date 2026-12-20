// tests/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's? How many of a drafter's
// stated-chance drafts does a window take?
//
// Simulated rounds with measured window costs (about 10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap;
//   6. a size measured too dear long ago is measured again.
// Drafter windows (stated chances, DeepSeek's measured shape: about 3.6 ms more per row on 13 ms):
//   7. drafts that are always accepted fill the window, which grows past a size measured too dear at the start;
//   8. middling chances stop the window where another row costs more than it returns;
//   9. a head that overstates its chances is calibrated down, and the window shrinks with it;
//  10. rows that cost little take more drafts at the same chances;
//  11. never more rows than the drafts, nor beyond the cap.
// A drafter with stated chances against a lookup proposal (choose_window):
//  12. no proposal keeps the drafter's window; a long, reliable copy takes a wider window than confident drafts would;
//  13. a short copy that keeps failing loses to confident drafts; windows past 8 rows stay within the cap.
// A drafter's drafts as a tree (tree_window):
//  14. a tree that is a path gets the path's window; a second draft after a token adds its chance to the window's;
//  15. the drafts that are not the first after their token are rated apart from a path's.
// Drafts drawn from the drafter's distribution (window(.., drawn), speculative sampling):
//  16. a drawn window is settled by the chances up to its last draft's and the one after: no chance past them moves
//      it, where the window with the most tokens per ms over every size is moved by them;
//  17. drawn drafts have rates of their own;
//  18. choose_over weighs a lookup proposal against a stated rate.
#include "granite/spec/draft_policy.hpp"

#include <cmath>
#include <cstdio>
#include <random>

using granite::spec::DraftPolicy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
double ds_cost(int t) { return 13.0 + 3.6 * (t - 1); }  // DeepSeek's round: verify + commit + draft
// rounds of a drafter whose drafts are each accepted with chance `q` (a fixed-seed draw), stating `stated`; returns the
// window the policy picks most often over the last half
int run(DraftPolicy& p, float stated, float q, int rounds, double (*c)(int)) {
    const float ch[5] = {stated, stated, stated, stated, stated};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    int seen[DraftPolicy::kMaxT + 1] = {};
    for (int i = 0; i < rounds; ++i) {
        const int t = p.window(ch, 5);
        int a = 0;
        while (a < t - 1 && u(rng) < q) ++a;
        p.observe_window(ch, t, a, c(t));
        if (2 * i >= rounds) ++seen[t];
    }
    int best = 1;
    for (int t = 1; t <= DraftPolicy::kMaxT; ++t)
        if (seen[t] > seen[best]) best = t;
    return best;
}
}  // namespace

int main() {
    std::printf("draft_policy_test\n");
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
        for (int i = 0; i < 300; ++i) p.observe(false, 4, 3, 0, cost(4));
        check(p.choose(4, 5, 40).lookup, "a size measured long ago is probed again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.999f, 0.999f, 0.999f, 0.999f, 0.999f};
        for (int i = 0; i < 20; ++i) {   // a cold start: size 6 measured dear beside size 1
            p.observe_window(nullptr, 1, 0, ds_cost(1));
            p.observe_window(ch, 6, 5, 3.0 * ds_cost(6));
        }
        check(p.window(ch, 5) < 6, "drafter: a size measured dear is not taken at first");
        const int t = run(p, 0.999f, 1.0f, 800, ds_cost);
        check(t == 6, "drafter: accepted drafts fill the window once its cost is known");
        check(p.cost_ms(6) < 1.2 * ds_cost(6), "drafter: the dear size's cost is measured again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
        const int t = run(p, 0.6f, 0.6f, 300, ds_cost);
        // E/cost at q 0.6: t1 1/13 = .0769, t2 1.6/16.6 = .0964, t3 1.96/20.2 = .0970, t4 2.18/23.8 = .0914
        check(t == 2 || t == 3, "drafter: middling chances stop at 2 or 3 rows");
        check(p.window(ch, 5) <= 3, "drafter: no deeper than the rows pay");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        const int t0 = run(p, 0.95f, 0.95f, 200, ds_cost);
        DraftPolicy o(6);
        const int t1 = run(o, 0.95f, 0.45f, 300, ds_cost);   // stated 0.95, accepted 0.45
        check(o.chance_rate(0.95f) < 0.7, "drafter: an overstated chance is calibrated down");
        check(t1 < t0, "drafter: the window shrinks with the calibrated chance");
        (void) ch;
    }
    {
        DraftPolicy p(6), q(6);
        const int t_dear = run(p, 0.75f, 0.75f, 300, ds_cost);
        const int t_cheap = run(q, 0.75f, 0.75f, 300, [](int t) { return 13.0 + 0.8 * (t - 1); });
        check(t_cheap > t_dear, "drafter: cheap rows take more drafts at the same chances");
    }
    {
        DraftPolicy p(4);
        const float ch[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        check(p.window(ch, 2) <= 3, "drafter: never more rows than drafts + 1");
        check(p.window(ch, 5) <= 4, "drafter: never beyond the cap");
        check(p.window(ch, 0) == 1, "drafter: no drafts, one row");
    }
    {
        DraftPolicy p(DraftPolicy::kMaxT);
        const float ch[DraftPolicy::kMaxT - 1] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        for (int i = 0; i < 200; ++i) {
            const int t = 1 + i % DraftPolicy::kMaxT;
            p.observe(true, t, t - 1, 40, 20.0 + 1.5 * (t - 1));   // copies behind long matches: all accepted, rows cheap
        }
        const DraftPolicy::Pick none = p.choose_window(ch, 7, 0, 0);
        check(!none.lookup && none.t == p.window(ch, 7), "drafter vs lookup: no proposal, the drafter's window");
        const DraftPolicy::Pick k = p.choose_window(ch, 7, 15, 40);
        check(k.lookup && k.t > 8, "drafter vs lookup: a long reliable copy takes a wide window");
        check(p.choose_window(ch, 7, 40, 40).t <= DraftPolicy::kMaxT, "drafter vs lookup: never beyond the cap");
        for (int i = 0; i < 200; ++i) p.observe(true, 6, 0, 4, 20.0 + 1.5 * 5);   // short matches: the first draft fails
        const float sure[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        check(!p.choose_window(sure, 7, 5, 4).lookup, "drafter vs lookup: a failing short copy loses to sure drafts");
    }
    {   // may_verify: a draft it rules out is in no window of any later chances, and stopping there keeps the window
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        bool sound = true, same = true;
        int stops = 0, asked = 0;
        for (int pass = 0; pass < 40; ++pass) {
            DraftPolicy p(6);
            const double row = 1.0 + 6.0 * u(rng);   // ms a row on top of a 15 ms round
            for (int i = 0; i < 30 + pass * 7; ++i) {
                float ch[5];
                for (float& c : ch) c = u(rng);
                const int t = p.window(ch, 5);
                int a = 0;
                while (a < t - 1 && u(rng) < ch[a]) ++a;
                p.observe_window(ch, t, a, 15.0 + row * (t - 1));
            }
            for (int k = 0; k < 200; ++k) {
                float ch[5];
                for (float& c : ch) c = u(rng) < 0.3f ? 0.99f + 0.01f * u(rng) : u(rng);
                const int n = 1 + k % 5;
                for (int j = 0; j < n; ++j) {
                    ++asked;
                    if (p.may_verify(ch, j, n)) continue;
                    ++stops;
                    const int cut = p.window(ch, j);   // the drafts made before the stop
                    for (int r = 0; r < 20; ++r) {
                        float full[5];
                        std::copy(ch, ch + 5, full);
                        for (int i = j + 1; i < n; ++i) full[i] = r == 0 ? 1.0f : u(rng);
                        const int t = p.window(full, n);
                        sound = sound && t <= j + 1;
                        same = same && t == cut;
                    }
                    break;
                }
            }
        }
        std::printf("  (may_verify stopped %d of %d asks)\n", stops, asked);
        check(sound, "may_verify: a draft ruled out is in no window of any later chances");
        check(same, "may_verify: the window of the drafts made is the full window");
        check(stops > asked / 10, "may_verify: drafts are ruled out");
        DraftPolicy p(6);
        for (int i = 0; i < 100; ++i) {   // prose-like: a first draft at 0.6, a second at 0.45
            const float ch[5] = {0.6f, 0.45f, 0.45f, 0.45f, 0.45f};
            const int t = p.window(ch, 2);
            p.observe_window(ch, t, i % 5 < 3 ? std::min(1, t - 1) : 0, 16.0 + 4.0 * (t - 1));
        }
        const float lo[2] = {0.6f, 0.2f};
        check(p.window(lo, 2) <= 2 && !p.may_verify(lo, 1, 2), "may_verify: a weak second draft is not made");
        const float none[1] = {0.0f};
        check(!p.may_verify(none, 0, 0) && !p.may_verify(none, 5, 5), "may_verify: no draft past the drafts or the cap");
    }
    {   // a drafter's tree
        DraftPolicy p(8);
        for (int i = 0; i < 7; ++i)
            for (int t = 1; t <= 8; ++t) p.observe(false, t, 0, 0, ds_cost(t));   // every size's cost is measured
        const float ch[5] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f};
        const int line[5] = {-1, 0, 1, 2, 3};
        double rate = 0.0;
        const int t = p.tree_window(ch, line, 5, &rate);
        check(t == p.window(ch, 5) && std::fabs(rate - p.window_rate(ch, 5)) < 1e-12, "tree: a path's tree is the path's window");
        // A and B after the first token, C after A; the path is A then C
        const float tc[3] = {0.5f, 0.4f, 0.5f}, pc[2] = {0.5f, 0.5f};
        const int tu[3] = {-1, -1, 0};
        check(p.tree_window(tc, tu, 3, &rate) >= 3 && rate > p.window_rate(pc, 2), "tree: a second draft after a token adds its chance");
        for (int i = 0; i < 200; ++i) {   // B is never the pick
            const bool kept[3] = {i % 2 == 0, false, i % 4 == 0};
            p.observe_tree(tc, tu, kept, 4, kept[0] + kept[2], ds_cost(4));
        }
        check(p.other_rate(0.4f) < 0.1 && std::fabs(p.chance_rate(0.4f) - 0.4) < 1e-6, "tree: its other drafts are rated apart");
        check(p.tree_window(tc, tu, 3, &rate) >= 1 && rate < p.window_rate(pc, 2) * 1.02, "tree: a draft that never pays stops adding");
    }
    {   // drawn drafts
        DraftPolicy p(8);
        for (int i = 0; i < 7; ++i)
            for (int t = 1; t <= 8; ++t) p.observe(false, t, 0, 0, ds_cost(t) + (t == 3 ? 9.0 : 0.0));   // three rows measured dear
        float ch[7] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        const int best = p.window(ch, 7), drawn = p.window(ch, 7, true);
        check(best >= 4 && drawn == 2, "drawn: the first draft that does not pay ends the window");
        for (int i = drawn; i < 7; ++i) ch[i] = 0.01f;
        check(p.window(ch, 7, true) == drawn && p.window(ch, 7) < best, "drawn: no chance past the window's moves it");
        // any costs, any chances: the window reads chance[0 .. t - 1] alone
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        bool settled = true;
        for (int k = 0; k < 400; ++k) {
            DraftPolicy q(16);
            for (int i = 0; i < 7; ++i)
                for (int t = 1; t <= 16; ++t) q.observe(false, t, 0, 0, 13.0 + 0.4 * t + 6.0 * u(rng));
            float c[15], c2[15];
            for (int i = 0; i < 15; ++i) c[i] = c2[i] = 0.3f + 0.7f * u(rng);
            const int t = q.window(c, 15, true);
            for (int i = t; i < 15; ++i) c2[i] = u(rng);
            settled = settled && q.window(c2, 15, true) == t;
        }
        check(settled, "drawn: the window is settled by the chances it has read");
        DraftPolicy r(8);
        const float half[5] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        for (int i = 0; i < 300; ++i) r.observe_window(half, 6, 5, ds_cost(6), true);
        check(r.drawn_rate(0.5f) > 0.9 && std::fabs(r.chance_rate(0.5f) - 0.5) < 1e-6, "drawn: rated apart from the best guesses");
        check(r.window(half, 5, true) > r.window(half, 5), "drawn: drafts kept more often take a wider window");
        check(!r.choose_over(4, 0.2, 0, 0).lookup && r.choose_over(4, 0.2, 0, 0).t == 4, "choose_over: no proposal keeps the window");
        for (int i = 0; i < 60; ++i) r.observe(true, 8, 7, 40, ds_cost(8));   // long copies that hold
        check(r.choose_over(3, 2.0 / ds_cost(3), 7, 40).lookup, "choose_over: a reliable copy beats a slow window");
        check(!r.choose_over(8, 100.0, 7, 40).lookup, "choose_over: and loses to a rate it cannot reach");
    }
    {   // an untimed policy ignores round times: the same outcomes give the same picks whatever the clock said
        DraftPolicy fast(8, 0.03, false), slow(8, 0.03, false);
        std::mt19937 rng(7);
        std::uniform_int_distribution<int> acc(0, 5);
        bool same = true;
        for (int i = 0; i < 300; ++i) {
            const int t = 2 + i % 6, a2 = std::min(acc(rng), t - 1), m = 3 + (i * 5) % 40;
            const bool lk = i % 3 == 0;
            fast.observe(lk, t, a2, m, 10.0 + 7.0 * t);
            slow.observe(lk, t, a2, m, 55.0 - 3.0 * t + (i % 11));
            const DraftPolicy::Pick x = fast.choose(t, 5 + i % 9, m), y = slow.choose(t, 5 + i % 9, m);
            same = same && x.lookup == y.lookup && x.t == y.t;
        }
        check(same, "untimed: the picks do not depend on the round times");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
