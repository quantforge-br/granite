// src/models/hy_v4_flash/kernels/draft_parity.cpp - GPU parity of the kernels of Hy4.1-flash's drafter (granite/models/hy_v4_flash/kernels.hpp)
// against FP64 host references that round where the kernels say they round; a block's rows the same whatever the block's length; both
// cards' launches of an exchange, one after the other on one card; and a microbench line for each kernel.
//   draft_parity [--no-bench] [--small] [SECTION...]     sections: attention rows products drafts
#include "parity.hpp"

namespace {

constexpr int kHalf = kEmbd / 2, kTokens = kVocab / 2;

/// BF16 values of any size around 1/50, fast.
std::vector<uint16_t> embeddings(size_t n, uint32_t seed) {
    std::vector<uint16_t> v(n);
    uint64_t x = seed * 0x9e3779b97f4a7c15ull + 1;
    for (uint16_t& b : v) x = x * 6364136223846793005ull + 1442695040888963407ull, b = (uint16_t) ((x >> 40 & 0x807f) | 0x3c00 | (x >> 60 & 1) << 7);
    return v;
}
/// All of a matrix's values.
std::vector<float> all_of(const Matrix& m) {
    std::vector<float> v((size_t) m.rows * m.cols);
    for (int r = 0; r < m.rows; ++r) {
        const Values one = m.row(r);
        std::copy(one.begin(), one.end(), v.begin() + (size_t) r * m.cols);
    }
    return v;
}
void rounded_row(Values& v) {
    for (size_t c = 0; c < v.size(); c += kUnit) round8(v.data() + c, kUnit);
}

// ---- a layer's attention ----
void attention_section() {
    constexpr int kHeads = kHeadsSparse / 2;
    Rng rng(21);
    Matrix qb(iqt::Q8_0, kHeads * kHeadDim, kQueryRank, rng);
    Units kb(kHeads * kLatent, kPlain, 0.06, rng), vb(kHeads * kHeadDim, kLatent, 0.05, rng);
    const std::vector<float> q_norm = floats(kQueryRank, 1, 0.2, rng), kv_norm = floats(kLatent, 1, 0.2, rng), sinks = floats(kHeads, 1, 1, rng);
    LatentWeights l;
    l.q_norm = dev(q_norm), l.kv_norm = dev(kv_norm);
    HeadWeights w;
    w.q_b = qb.on, w.k_b = kb.on, w.v_b = vb.on, w.sinks = dev(sinks);
    std::vector<std::vector<Values>> q_rows((size_t) kHeads);
    for (int h = 0; h < kHeads; h += 5)
        for (int r = 0; r < kHeadDim; ++r) q_rows[h].push_back(qb.row(h * kHeadDim + r));
    const int kPositions = 16384;
    std::vector<int8_t> latent((size_t) kPositions * kLatent);
    std::vector<uint16_t> scale((size_t) kPositions * kKeyGroups), rope((size_t) kPositions * kRope);
    std::uniform_real_distribution<float> size(0.005f, 0.015f);
    std::normal_distribution<double> d(0, 1);
    for (int8_t& v : latent) v = (int8_t) ((int) (rng() % 255) - 127);
    for (uint16_t& v : scale) v = f16_from_f32(size(rng));
    for (uint16_t& v : rope) v = bf16_bits(d(rng));
    SparseCache c;
    c.latent = dev(latent), c.scale = dev(scale), c.rope = dev(rope);
    const int T = kDrafts;
    const std::vector<int> cases = g_small ? std::vector<int>{1, 2050} : std::vector<int>{1, 3, 64, 2050, 16000};
    for (const int pos : cases) {
        const std::string name = "attention at " + std::to_string(pos);
        const std::vector<float> q = floats((size_t) T * kQueryRank, 0, 2, rng), gate = floats((size_t) T * kHeads * kHeadDim, 0, 1, rng);
        std::vector<float> kv = floats((size_t) T * kKeyRow, 0, 2, rng);
        // among thousands of rows the block's few count only when their scores stand out: their turned values, which no norm evens out, do it
        for (size_t i = 0; i < kv.size() && pos > kPicked; ++i)
            if (i % kKeyRow >= kLatent) kv[i] *= 2;
        // the list of the third row of a window: its pools at random, and its own
        const int row = 2, own_pool = (pos - 1) / kPool;
        std::vector<int32_t> pools;
        for (int n = 0; n < own_pool; ++n) pools.push_back(n);
        std::shuffle(pools.begin(), pools.end(), rng);
        pools.resize((size_t) std::min(own_pool, kPools - 1));
        std::sort(pools.begin(), pools.end());
        pools.push_back(own_pool);
        std::vector<int32_t> picked((size_t) 4 * (kPools + 1), -7);
        picked[(size_t) row * (kPools + 1)] = (int32_t) pools.size();
        std::copy(pools.begin(), pools.end(), picked.begin() + row * (kPools + 1) + 1);
        const DraftPlace* at = dev(std::vector<DraftPlace>{{place_at(pos), 0, row}});
        const int32_t* const on_picked = dev(picked);
        const Opened o{dev(q), dev(kv), dev(gate)};
        const auto run = [&](int n, LatentRows& own) {
            SparseWork k;
            k.codes = alloc<int8_t>((size_t) n * kHeads * kLatent), k.scale = alloc<float>((size_t) n * kHeads * kKeyGroups), k.turned = alloc<uint16_t>((size_t) n * kHeads * kRope);
            k.picked = alloc<int32_t>(kPools + 1);
            k.means = alloc<uint16_t>((size_t) n * kSparseParts * kHeads * kLatent), k.parts = alloc<float>((size_t) n * kSparseParts * kHeads * 2);
            own = {alloc<int8_t>((size_t) n * kLatent), alloc<uint16_t>((size_t) n * kKeyGroups), alloc<uint16_t>((size_t) n * kRope)};
            const Act8 out = blank(n, kHeads * kHeadDim);
            draft_queries(l, w, kHeads, o, on_picked, at, n, own, k, nullptr);
            draft_heads(kHeads, at, n, c, k, nullptr);
            draft_values(w, kHeads, o.gate, n, own, k, out, nullptr);
            if (n == T && pos > 2048) {
                const double bytes = (double) n * kPicked * (kLatent + 2 * kKeyGroups + 2 * kRope);
                bench("draft queries", (double) (qb.bytes.size() + kb.bytes.size()), [&] { draft_queries(l, w, kHeads, o, on_picked, at, n, own, k, nullptr); });
                bench("draft heads", bytes, [&] { draft_heads(kHeads, at, n, c, k, nullptr); });
                bench("draft values", (double) vb.bytes.size(), [&] { draft_values(w, kHeads, o.gate, n, own, k, out, nullptr); });
            }
            return out;
        };
        LatentRows own, own3;
        const Fetched got(run(T, own), T, kHeads * kHeadDim), three(run(3, own3), 3, kHeads * kHeadDim);
        expect(got.same_row(0, three, 0) && got.same_row(1, three, 1) && got.same_row(2, three, 2), name + ": a shorter block's rows have the same bits");
        // the rows' latents
        const auto latents = host(own.latent, (size_t) T * kLatent);
        const auto scales = host(own.scale, (size_t) T * kKeyGroups), ropes = host(own.rope, (size_t) T * kRope);
        double worst = 0, turned = 0;
        for (int t = 0; t < T; ++t) {
            Values v(kv.begin() + (size_t) t * kKeyRow, kv.begin() + (size_t) (t + 1) * kKeyRow);
            norm_row(v.data(), kLatent, kv_norm.data());
            for (int j = 0; j < kLatent; ++j) {
                const double s = f32_from_f16(scales[(size_t) t * kKeyGroups + j / kKeyGroup]);
                worst = larger(worst, std::fabs(latents[(size_t) t * kLatent + j] * s - v[j]) / s);
            }
            for (int i = 0; i < kRope / 2; ++i) {
                double a = v[kLatent + 2 * i], b = v[kLatent + 2 * i + 1];
                const double top = std::hypot(a, b);
                turn(a, b, pos + kAhead + t, i, kThetaSparse);
                const uint16_t* const have = ropes.data() + (size_t) t * kRope + 2 * i;
                turned = larger(turned, std::max({0.0, std::fabs(bf16_value(have[0]) - a) - std::fabs(a) * 0x1p-8, std::fabs(bf16_value(have[1]) - b) - std::fabs(b) * 0x1p-8}) / top);
            }
        }
        within(worst, 0.501, name + ": the rows' latents, in steps"), within(turned, 1e-6, name + ": and their turned values");
        // the values
        worst = 0;
        double squares = 0, all_squares = 0, inside = 0;
        int ties = 0, compared = 0;
        const auto head_error = [&](int t, int h) {
            g_ties.start();
            Values y(q.begin() + (size_t) t * kQueryRank, q.begin() + (size_t) (t + 1) * kQueryRank);
            norm_row(y.data(), kQueryRank, q_norm.data());
            rounded_row(y);
            Values query(kHeadDim);
            for (int r = 0; r < kHeadDim; ++r)
                for (int j = 0; j < kQueryRank; ++j) query[r] += q_rows[h][r][j] * y[j];
            for (int i = 0; i < kRope / 2; ++i) turn(query[kPlain + 2 * i], query[kPlain + 2 * i + 1], pos + kAhead + t, i, kThetaSparse);
            for (double& v : query) v = rounded_bf16(v);
            Values taken(kLatent);
            for (int r = 0; r < kLatent; ++r)
                for (int j = 0; j < kPlain; ++j) taken[r] += kb(h * kLatent + r, j) * query[j];
            for (int j = 0; j < kLatent; j += kKeyGroup) round8(taken.data() + j, kKeyGroup);
            struct Cell { const int8_t* latent; const uint16_t *scale, *rope; double score; };
            std::vector<Cell> cells;
            for (int n : pools)
                for (int p = n * kPool; p < (n + 1) * kPool && p < pos; ++p) cells.push_back({latent.data() + (size_t) p * kLatent, scale.data() + (size_t) p * kKeyGroups, rope.data() + (size_t) p * kRope, 0});
            const size_t before = cells.size();
            for (int e = 0; e <= t; ++e) cells.push_back({latents.data() + (size_t) e * kLatent, scales.data() + (size_t) e * kKeyGroups, ropes.data() + (size_t) e * kRope, 0});
            double top = sinks[h], all = 0, mine = 0;
            for (Cell& x : cells) {
                for (int j = 0; j < kLatent; ++j) x.score += taken[j] * x.latent[j] * f32_from_f16(x.scale[j / kKeyGroup]);
                for (int j = 0; j < kRope; ++j) x.score += query[kPlain + j] * bf16_value(x.rope[j]);
                top = std::max(top, x.score /= 16);
            }
            for (Cell& x : cells) all += x.score = std::exp(x.score - top);
            for (size_t i = before; i < cells.size(); ++i) mine += cells[i].score;
            all += std::exp(sinks[h] - top);
            inside = std::max(inside, mine / all);
            Values mean(kLatent);
            for (const Cell& x : cells)
                for (int j = 0; j < kLatent; ++j) mean[j] += x.score / all * x.latent[j] * f32_from_f16(x.scale[j / kKeyGroup]);
            for (double& v : mean) v = bf16(v);
            double error = 0;
            squares = 0;
            for (int r = 0; r < kHeadDim; ++r) {
                double v = 0;
                for (int j = 0; j < kLatent; ++j) v += vb(h * kHeadDim + r, j) * mean[j];
                const size_t col = (size_t) h * kHeadDim + r;
                v *= sigmoid(gate[(size_t) t * kHeads * kHeadDim + col]);
                const double e = std::fabs(got(t, (int) col) - v) / std::max(got.s[((size_t) t * kHeads * kHeadDim + col) / kUnit], 1e-30f);
                error = larger(error, e), squares += e * e;
            }
            return error;
        };
        constexpr double kBound = 0.9;   // as of a window's values: a part's means are FP16 and their sum BF16
        for (int t = 0; t < T; t += 3)
            for (int h = 0; h < kHeads; h += g_small ? 10 : 5) {
                g_ties.other.clear();
                double e = head_error(t, h);
                auto close = g_ties.close;
                std::sort(close.begin(), close.end());
                for (size_t i = 0; i < close.size() && i < 8 && e > kBound; ++i) {
                    g_ties.other.insert(close[i].second);
                    const double old = squares, f = head_error(t, h);
                    if (f < e) e = f, ++ties;
                    else squares = old, g_ties.other.erase(close[i].second);
                }
                g_ties.other.clear();
                worst = larger(worst, e), all_squares += squares, compared += kHeadDim;
            }
        within(worst, kBound, name + ": values, in steps of their rounding, " + std::to_string(ties) + " ties taken the other way");
        within(std::sqrt(all_squares / compared), 0.31, name + ": their root mean square, 0.289 at the best");
        expect(inside > 0.1, name + ": the block's own rows have a share of a row's probability, " + std::to_string(inside));
    }
    release();
}

// ---- the rows between sublayers ----

/// The work of a block of T rows on one of two cards, which are the same card here.
struct Block {
    DraftWork k[2];
    explicit Block(int T) {
        for (DraftWork& w : k) {
            w.x = alloc<float>((size_t) T * kEmbd), w.token = alloc<uint16_t>(kEmbd), w.fused = alloc<float>(kHalf);
            w.lead = alloc<float>((size_t) T * kEmbd), w.chance = alloc<float>(T), w.logits = alloc<float>((size_t) T * kTokens);
            w.parts = alloc<float>((size_t) kHalf / kTileRows * kDraftRank), w.delta = alloc<float>(kDraftRank), w.best = alloc<uint64_t>(2), w.count = alloc<uint32_t>(4);
            must(cudaHostAlloc(&w.found, kDrafts * 8, cudaHostAllocMapped)), must(cudaHostAlloc(&w.sure, kDrafts * 4, cudaHostAllocMapped));
            for (Link* l : {&w.token_link, &w.fused_link, &w.delta_link, &w.best_link}) l->from = alloc<uint32_t>(kHalf);
        }
        for (int i = 0; i < 2; ++i)
            for (Link DraftWork::*l : {&DraftWork::token_link, &DraftWork::fused_link, &DraftWork::delta_link, &DraftWork::best_link}) (k[i].*l).to = (k[1 - i].*l).from;
    }
    ~Block() {
        for (DraftWork& w : k) must(cudaFreeHost(w.found)), must(cudaFreeHost(w.sure));
    }
    bool idle() const {
        bool zero = true;
        for (const DraftWork& w : k) {
            zero = zero && all_zero(host(w.count, 4)) && host(w.best, 2)[1] == 0;
            for (const Link* l : {&w.token_link, &w.fused_link, &w.delta_link, &w.best_link}) zero = zero && all_zero(host(l->from, (size_t) kHalf));
        }
        return zero;
    }
};

void rows_section() {
    Rng rng(22);
    const int T = kDrafts;
    const std::vector<uint16_t> table = embeddings((size_t) 4 * kEmbd, 5);   // tokens 700 .. 703 of a card
    const uint16_t* const embd = dev(table) - (size_t) 700 * kEmbd;
    Matrix fuse[2] = {Matrix(iqt::Q8_0, kHalf, 2 * kEmbd, rng), Matrix(iqt::Q8_0, kHalf, 2 * kEmbd, rng)};
    const std::vector<float> token_norm = floats(kEmbd, 1, 0.2, rng), state_norm = floats(kEmbd, 1, 0.2, rng), after = floats(kEmbd, 0.5, 0.2, rng), next = floats(kEmbd, 1, 0.3, rng),
                             correct = floats(kEmbd, 1, 0.3, rng), confidence = floats(kEmbd + kDraftRank, 0, 0.1, rng);
    std::vector<float> gates[kFusedRows];
    const std::vector<uint16_t> mask = embeddings(kEmbd, 6);
    DraftWeights w[2];
    for (auto& g : gates) g = floats(kEmbd, 0, 0.5, rng);
    for (int c = 0; c < 2; ++c) {
        w[c].fuse = fuse[c].on, w[c].token_norm = dev(token_norm), w[c].state_norm = dev(state_norm), w[c].mask = dev(mask), w[c].confidence = dev(confidence), w[c].correct_state_norm = dev(correct);
        for (int g = 0; g < kFusedRows; ++g) w[c].gate[g] = dev(gates[g]);
    }
    const Rows states(3, kEmbd, rng);
    Block block(T);
    for (const int token : {702, kTokens + 701}) {
        const int holder = token / kTokens, row = holder ? 1 : 2;
        const std::string name = "rows after a token of card " + std::to_string(holder);
        const DraftPlace* at = dev(std::vector<DraftPlace>{{place_at(50), token, row}});
        for (int c : {holder, 1 - holder}) draft_fuse(w[c], c, embd, at, states.on_b, block.k[c], g_abort, nullptr);
        // the reference: both halves of what the first rows get
        const uint16_t* const e = table.data() + (size_t) (token % kTokens - 700) * kEmbd;
        Values x(2 * kEmbd), fused(kEmbd), size(kEmbd);
        for (int c = 0; c < kEmbd; ++c) x[c] = bf16_value(e[c]), x[kEmbd + c] = states.wide(row, c);
        norm_row(x.data(), kEmbd, token_norm.data()), norm_row(x.data() + kEmbd, kEmbd, state_norm.data());
        rounded_row(x);
        double worst = 0;
        for (int c = 0; c < 2; ++c) {
            const auto got = host(block.k[c].fused, kHalf);
            for (int r = 0; r < kHalf; ++r) {
                const Values v = fuse[c].row(r);
                Sum s;
                for (int j = 0; j < 2 * kEmbd; ++j) s.add(v[j], x[j]);
                fused[(size_t) c * kHalf + r] = got[r], worst = larger(worst, s.error(got[r]));   // the kernel's from here on
            }
        }
        within(worst, 3e-5, name + ": what the first rows get");
        const auto kept = host(block.k[0].token, kEmbd), other = host(block.k[1].token, kEmbd);
        expect(std::memcmp(kept.data(), e, kEmbd * 2) == 0 && kept == other, name + ": both cards have the token's embedding");
        // the start, an attention's output, a feed-forward block's
        std::vector<Values> h((size_t) T, Values(kEmbd));
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < kEmbd; ++c) h[t][c] = bf16_value(t ? mask[c] : e[c]) + (t < kFusedRows ? fused[c] * gates[t][c] : 0);
        const auto check = [&](const std::string& what, const DraftRead (&r)[2], bool last) {
            double ex = 0, eb = 0, eq = 0, es = 0, ec = 0;
            bool same_cards = true;
            const auto x0 = host(block.k[0].x, (size_t) T * kEmbd), x1 = host(block.k[1].x, (size_t) T * kEmbd);
            const auto b0 = host(r[0].b, x0.size()), b1 = host(r[1].b, x0.size());
            const Fetched q0(r[0].q, T, kEmbd), q1(r[1].q, T, kEmbd), s0(last ? r[0].state : r[0].q, T, kEmbd);
            const auto chance = host(block.k[0].chance, T);
            for (int t = 0; t < T; ++t) {
                const double top = spread(h[t]);
                for (int c = 0; c < kEmbd; ++c) ex = larger(ex, std::fabs(x0[(size_t) t * kEmbd + c] - h[t][c]) / top), h[t][c] = x0[(size_t) t * kEmbd + c];
                Values v = h[t];
                norm_row(v.data(), kEmbd, next.data());
                Sum sure;
                for (int c = 0; c < kEmbd; ++c) {
                    eb = larger(eb, std::max(0.0, std::fabs(bf16_value(b0[(size_t) t * kEmbd + c]) - v[c]) - std::fabs(v[c]) * 0x1p-8));
                    eq = larger(eq, std::fabs(q0(t, c) - v[c]) / q0.s[((size_t) t * kEmbd + c) / kUnit]);
                    sure.add(confidence[c], v[c]);
                }
                if (last) {
                    norm_row(v.data(), kEmbd, correct.data());
                    for (int c = 0; c < kEmbd; ++c) es = larger(es, std::fabs(s0(t, c) - v[c]) / s0.s[((size_t) t * kEmbd + c) / kUnit]);
                    ec = larger(ec, sure.error(chance[t]));
                }
                same_cards = same_cards && q0.same_row(t, q1, t);
            }
            within(ex, 1e-6, name + ", " + what + ": the residual"), within(eb, 1e-6, name + ", " + what + ": what is read, BF16"), within(eq, 0.501, name + ", " + what + ": what is read, in steps");
            if (last) within(es, 0.501, name + ", " + what + ": for the correction, in steps"), within(ec, 1e-6, name + ", " + what + ": the confidence");
            expect(same_cards && x0 == x1 && b0 == b1, name + ", " + what + ": the same on both cards");
        };
        const float* const by = dev(next);
        DraftRead read[2];
        for (DraftRead& r : read) r = {by, alloc<uint16_t>((size_t) T * kEmbd), blank(T, kEmbd), false, blank(T, kEmbd)};
        for (int c = 0; c < 2; ++c) draft_step(w[c], c, {}, read[c], T, block.k[c], g_abort, nullptr);
        check("the start", read, false);
        for (const bool normed : {true, false}) {
            const Output out(T, rng);
            // card 1 has as its own what card 0 gets, and the other way round
            std::vector<uint16_t> theirs(out.own.size());
            std::vector<uint32_t> mine(out.words.size());
            for (size_t i = 0; i < mine.size(); ++i) {
                const uint32_t v = ~out.words[i];
                theirs[2 * i] = (uint16_t) v, theirs[2 * i + 1] = (uint16_t) (v >> 16);
                mine[i] = filled(out.own[2 * i] | (uint32_t) out.own[2 * i + 1] << 16);
            }
            uint32_t* const words[2] = {dev(out.words), dev(mine)};
            const uint16_t* const own[2] = {dev(out.own), dev(theirs)};
            for (DraftRead& r : read) r.last = !normed;
            for (int c = 0; c < 2; ++c) draft_step(w[c], c, {own[c], {nullptr, words[c]}, normed ? dev(after) : nullptr}, read[c], T, block.k[c], g_abort, nullptr);
            for (int t = 0; t < T; ++t) {
                Values u = out.sum[t];
                if (normed) norm_row(u.data(), kEmbd, after.data());
                for (int c = 0; c < kEmbd; ++c) h[t][c] += u[c];
            }
            check(normed ? "an attention's output" : "a feed-forward block's", read, !normed);
            expect(all_zero(host(words[0], out.words.size())) && all_zero(host(words[1], out.words.size())), name + ": the words are empty");
        }
        expect(block.idle(), name + ": nothing stays in the exchanges");
    }
    if (g_bench) {
        const DraftPlace* at = dev(std::vector<DraftPlace>{{place_at(50), 702, 0}});
        DraftWork k = block.k[0];
        k.token_link.to = k.fused_link.to = nullptr;
        bench("draft fuse", (double) fuse[0].bytes.size(), [&] { draft_fuse(w[0], 0, embd, at, states.on_b, k, g_abort, nullptr); });
    }
    release();
}

// ---- the feed-forward block, and the correction's states ----
void products_section() {
    Rng rng(23);
    const int T = kDrafts;
    for (const bool lead : {false, true}) {
        const int cols = (lead ? kEmbd : kDraftFf) / 2;
        Matrix m(iqt::Q8_0, 2 * cols, kEmbd, rng);   // 16 rows of the gate, 16 of the other, ..
        const Rows x(T, kEmbd, rng);
        const std::string name = lead ? "the correction's states" : "the feed-forward block";
        const Act8 out = blank(T, cols), alone = blank(1, cols);
        float *y = alloc<float>((size_t) T * 2 * cols), *z = alloc<float>((size_t) 2 * cols);
        if (lead) draft_lead(m.on, x.on, T, y, nullptr), draft_lead(m.on, x.from(5), 1, z, nullptr);
        else draft_in(m.on, x.on, T, out, nullptr), draft_in(m.on, x.from(5), 1, alone, nullptr);
        const auto got = host(y, (size_t) T * 2 * cols), one = host(z, (size_t) 2 * cols);
        const Fetched q(out, T, cols), q1(alone, 1, cols);
        double worst = 0;
        for (int r = 0; r < cols; r += g_small ? 13 : 3) {
            const Values g = m.row(r / 16 * 32 + r % 16), u = m.row(r / 16 * 32 + 16 + r % 16);
            for (int t = 0; t < T; t += 3) {
                Sum a, b;
                for (int c = 0; c < kEmbd; ++c) a.add(g[c], x.code(t, c)), b.add(u[c], x.code(t, c));
                if (lead) worst = larger(worst, std::max(a.error(got[(size_t) t * 2 * cols + r]), b.error(got[((size_t) t * 2 + 1) * cols + r])));
                else worst = larger(worst, std::fabs(q(t, r) - silu(a.v) * b.v) / std::max(q.s[((size_t) t * cols + r) / kUnit], 1e-30f));
            }
        }
        within(worst, lead ? 1e-6 : 0.502, name + (lead ? "" : ", in steps"));
        expect(lead ? same(got, (size_t) 5 * 2 * cols, one, 0, (size_t) 2 * cols) : q.same_row(5, q1, 0), name + ": a row alone has the same bits");
        bench(lead ? "draft lead" : "draft in", (double) m.bytes.size(), [&] { lead ? draft_lead(m.on, x.on, T, y, nullptr) : draft_in(m.on, x.on, T, out, nullptr); });
        release();
    }
}

// ---- from draft to draft ----
void drafts_section() {
    Rng rng(24);
    const int T = kDrafts;
    const std::vector<uint16_t> table[2] = {embeddings((size_t) kTokens * kEmbd, 7), embeddings((size_t) kTokens * kEmbd, 8)};
    const Matrix token[2] = {Matrix(iqt::Q8_0, kEmbd, kEmbd, rng), Matrix(iqt::Q8_0, kEmbd, kEmbd, rng)};
    const Units down[2] = {Units(kDraftRank, kHalf, 0.03, rng), Units(kDraftRank, kHalf, 0.03, rng)};
    const Matrix out[2] = {Matrix(iqt::Q8_0, kTokens / 2, 256, rng), Matrix(iqt::Q8_0, kTokens / 2, 256, rng)};   // a tile: 32 tokens, 16 a half of its columns
    const std::vector<float> norm = floats(kEmbd, 1, 0.2, rng), scale = floats(kDrafts, 0.05, 0.01, rng), confidence = floats(kEmbd + kDraftRank, 0, 0.1, rng), bias = floats(1, 0, 1, rng);
    std::vector<float> token_values[2] = {all_of(token[0]), all_of(token[1])}, out_values[2] = {all_of(out[0]), all_of(out[1])};
    DraftWeights w[2];
    const uint16_t* embd[2];
    Block block(T);
    std::vector<float> lead[2], chance = floats(T, 0, 1, rng), logits[2];
    for (int c = 0; c < 2; ++c) {
        embd[c] = dev(table[c]);
        w[c].correct_token = token[c].on, w[c].down = down[c].on, w[c].out = out[c].on;
        w[c].correct_token_norm = dev(norm), w[c].scale = dev(scale), w[c].confidence = dev(confidence), w[c].bias = dev(bias);
        lead[c] = floats((size_t) T * kEmbd, 0, 1, rng), logits[c] = floats((size_t) T * kTokens, 0, 3, rng);
    }
    const std::vector<uint16_t> anchor = embeddings(kEmbd, 9);
    const auto fill = [&](float* to, const std::vector<float>& from) { must(cudaMemcpy(to, from.data(), from.size() * 4, cudaMemcpyHostToDevice)); };
    for (int c = 0; c < 2; ++c) {
        DraftWork& k = block.k[c];
        fill(k.lead, lead[c]), fill(k.chance, chance), fill(k.logits, logits[c]);
        must(cudaMemcpy(k.token, anchor.data(), kEmbd * 2, cudaMemcpyHostToDevice));
    }
    const auto draft = [&](int n) {
        for (int j = 0; j < n; ++j) {
            for (int c = 0; c < 2; ++c) draft_correct(w[c], c, embd[c], j, block.k[c], g_abort, nullptr);
            for (int c = 0; c < 2; ++c) draft_pick(w[c], c, embd[c], j, j + 1 < n, block.k[c], g_abort, nullptr);
        }
        must(cudaDeviceSynchronize());
    };
    draft(T);
    double worst = 0, sure = 0;
    bool found = true, agree = true;
    int last = -1, from[2] = {};
    std::string drafts;
    for (int j = 0; j < T; ++j) {
        Values x((size_t) kEmbd);
        const uint16_t* const e = last < 0 ? anchor.data() : table[last / kTokens].data() + (size_t) (last % kTokens) * kEmbd;
        for (int c = 0; c < kEmbd; ++c) x[c] = bf16_value(e[c]);
        norm_row(x.data(), kEmbd, norm.data());
        rounded_row(x);
        Values delta((size_t) kDraftRank);
        for (int c = 0; c < 2; ++c)
            for (int r = 0; r < kHalf; ++r) {
                double g = lead[c][(size_t) j * kEmbd + r], u = lead[c][(size_t) j * kEmbd + kHalf + r];
                const float *a = token_values[c].data() + (size_t) (r / 16 * 32 + r % 16) * kEmbd, *b = a + (size_t) 16 * kEmbd;
                for (int i = 0; i < kEmbd; ++i) g += a[i] * x[i], u += b[i] * x[i];
                const double hidden = bf16(silu(g) * u);
                for (int d = 0; d < kDraftRank; ++d) delta[d] += down[c](d, r) * hidden;
            }
        double chances = chance[j] + bias[0];
        for (int d = 0; d < kDraftRank; ++d) delta[d] *= scale[j], chances += delta[d] * confidence[kEmbd + d];
        rounded_row(delta);
        uint64_t key[2];
        for (int c = 0; c < 2; ++c) {
            std::vector<double> y((size_t) kTokens);
            int best = 0;
            double size = 0;
            for (int v = 0; v < kTokens; ++v) {
                y[v] = logits[c][(size_t) j * kTokens + v];
                const float* const row = out_values[c].data() + (size_t) (v / 32 * 16 + v % 16) * 256 + (v % 32 / 16) * 128;
                double s = 0;
                for (int d = 0; d < kDraftRank; ++d) s += row[d] * delta[d];
                y[v] += s, size = std::max(size, std::fabs(s));
                if (y[v] > y[best]) best = v;
            }
            key[c] = block.k[c].found[j];
            const int have = draft_token(key[c]);
            const uint32_t order = (uint32_t) (key[c] >> 32);
            const float value = std::bit_cast<float>(order & 0x80000000u ? order & 0x7fffffffu : ~order);
            const bool inside = have / kTokens == c && have >= 0 && have < kVocab;
            found = found && inside && (have % kTokens == best || y[best] - y[have % kTokens] < 1e-3);
            if (inside) worst = larger(worst, std::fabs(value - y[have % kTokens]) / size);
        }
        agree = agree && block.k[0].sure[j] == block.k[1].sure[j];
        sure = larger(sure, std::fabs(block.k[0].sure[j] - sigmoid(chances)));
        last = draft_token(std::max(key[0], key[1])), ++from[last / kTokens], drafts += " " + std::to_string(last);
    }
    expect(found, "drafts: each card's likeliest token," + drafts);
    expect(from[0] && from[1], "drafts: some from each card");
    within(worst, 1e-5, "drafts: their logits, to the size of what the correction adds"), within(sure, 1e-5, "drafts: how sure they are");
    expect(agree, "drafts: the cards agree on it");
    expect(block.idle(), "drafts: nothing stays in the exchanges");
    const std::vector<uint64_t> all(block.k[0].found, block.k[0].found + T);
    draft(3);
    expect(std::equal(all.begin(), all.begin() + 3, block.k[0].found) && block.idle(), "drafts: three are the first three of seven");
    bench("two cards' draft, on one", 2.0 * (token[0].bytes.size() + down[0].bytes.size() + out[0].bytes.size()) * T, [&] { draft(T); }, 50);
    release();
}

}  // namespace

int main(int argc, char** argv) { return run_sections(argc, argv, {{"attention", attention_section}, {"rows", rows_section}, {"products", products_section}, {"drafts", drafts_section}}); }
