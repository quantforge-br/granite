// src/models/hy_v4_flash/kernels/prompts_parity.cpp - GPU parity of the kernels of a prompt's rows (granite/models/hy_v4_flash/kernels.hpp):
// against FP64 host references that round where the kernels round, or against the window kernels where both have the same bits; a row's
// bits the same alone and among others; and a microbench line for each kernel at a full run.
//   prompts_parity [--no-bench] [--small] [SECTION...]     sections: open out window sparse dense streams engram experts
#include "parity.hpp"

#include <map>
#include <numeric>

namespace {

constexpr int kSome = 131;                       // rows: a full pass over a matrix and the start of another
const std::vector<int> kLooked = {0, 6, 127, 128, 130};
constexpr int kAlone = 129;                       // the row that is also run alone

/// How far an FP16 value is from `want`, but for its own rounding.
double beyond16(double got, double want) { return std::max(0.0, std::fabs(got - want) - std::fabs(want) * 0x1p-11 - 0x1p-25); }

/// The angles of the rows from `pos` on, for one kind of layer.
const float* angles_from(int pos, int n, bool sparse) {
    const RowAngles a{alloc<float>((size_t) n * kRope), alloc<float>((size_t) n * kRope)};
    prompt_angles(places_from(pos, n), n, a, nullptr);
    return sparse ? a.sparse : a.window;
}

void open_section() {
    for (const int type : {iqt::IQ4_XS, iqt::Q4_K}) {
        Rng rng(11);
        const bool sparse = type == iqt::Q4_K;
        const int heads = g_small ? 2 : sparse ? kHeadsSparse / 2 : kHeadsWide / 2, cols = heads * kHeadDim, T = kSome;
        Units qa(kQueryRank, kEmbd, 0.02, rng), kv(kKeyRow, kEmbd, 0.02, rng), key(kIndexDim, kEmbd, 0.02, rng);
        Matrix gate(type, cols, kEmbd, rng), qb(iqt::Q8_0, cols, kQueryRank, rng);
        Units kb(heads * kLatent, kPlain, 0.06, rng);
        const std::vector<float> q_norm = floats(kQueryRank, 1, 0.2, rng);
        Rows x(T, kEmbd, rng);
        LatentWeights l;
        l.q_a = qa.on, l.kv_a = kv.on, l.q_norm = dev(q_norm);
        HeadWeights w;
        w.q_b = qb.on, w.k_b = kb.on;
        const int pos = 70001;
        struct Out {
            Opened o;
            uint16_t *sigmoids, *b;
            Act8 inner;
            HeadQueries q;
        };
        const auto run = [&](int first, int n) {
            Out r;
            r.o = {alloc<float>((size_t) n * kQueryRank), alloc<float>((size_t) n * kKeyRow), nullptr, sparse ? alloc<float>((size_t) n * kIndexDim) : nullptr};
            r.sigmoids = alloc<uint16_t>((size_t) n * cols), r.b = sparse ? alloc<uint16_t>((size_t) n * kQueryRank) : nullptr, r.inner = blank(n, kQueryRank);
            r.q = {alloc<int8_t>((size_t) n * heads * kLatent), alloc<float>((size_t) n * heads * kKeyGroups), alloc<uint16_t>((size_t) n * heads * kRope)};
            prompt_open(l, sparse ? key.on : nullptr, gate.on, heads, x.on_b + (size_t) first * kEmbd, x.from(first), n, r.o, r.sigmoids, nullptr);
            prompt_inner(l, r.o.q, n, r.inner, r.b, nullptr);
            prompt_queries(w, heads, r.inner, angles_from(pos + first, n, sparse), n, r.q, nullptr);
            return r;
        };
        const Out all = run(0, T), one = run(kAlone, 1);
        const std::string name = std::string("open ") + (sparse ? "sparse" : "wide");
        const auto check = [&](const char* what, const Units& u, const float* got, const float* alone) {
            const auto y = host(got, (size_t) T * u.rows), z = host(alone, (size_t) u.rows);
            double worst = 0;
            for (int t : kLooked)
                for (int r = 0; r < u.rows; r += g_small ? 7 : 1) {
                    Sum s;
                    for (int c = 0; c < u.cols; ++c) s.add(u(r, c), x.wide(t, c));
                    worst = larger(worst, s.error(y[(size_t) t * u.rows + r]));
                }
            within(worst, 2e-6, name + " " + what);
            expect(same(y, (size_t) kAlone * u.rows, z, 0, u.rows), name + " " + what + ": a row alone has the same bits");
        };
        check("q_a", qa, all.o.q, one.o.q), check("kv_a", kv, all.o.kv, one.o.kv);
        if (sparse) check("index key", key, all.o.key, one.o.key);
        {   // what a cache takes, alone
            const Opened o{nullptr, alloc<float>((size_t) T * kKeyRow), nullptr, sparse ? alloc<float>((size_t) T * kIndexDim) : nullptr};
            prompt_open(l, sparse ? key.on : nullptr, gate.on, heads, x.on_b, x.on, T, o, nullptr, nullptr);
            expect(host(o.kv, (size_t) T * kKeyRow) == host(all.o.kv, (size_t) T * kKeyRow) && (!sparse || host(o.key, (size_t) T * kIndexDim) == host(all.o.key, (size_t) T * kIndexDim)), name + " without the queries");
        }
        const auto g = host(all.sigmoids, (size_t) T * cols), g1 = host(one.sigmoids, (size_t) cols);
        double worst = 0;
        for (int r = 0; r < cols; r += g_small ? 5 : 37) {
            const Values v = gate.row(r);
            for (int t : kLooked) {
                Sum s;
                for (int c = 0; c < kEmbd; ++c) s.add(v[c], x.code(t, c));
                worst = larger(worst, beyond16(f32_from_f16(g[(size_t) t * cols + r]), sigmoid(s.v)));
            }
        }
        within(worst, 2e-5, name + " gate");
        expect(same(g, (size_t) kAlone * cols, g1, 0, cols), name + " gate: a row alone has the same bits");
        // the inner queries
        const auto q = host(all.o.q, (size_t) T * kQueryRank);
        const Fetched inner(all.inner, T, kQueryRank), inner1(one.inner, 1, kQueryRank);
        const auto wide = sparse ? host(all.b, (size_t) T * kQueryRank) : std::vector<uint16_t>();
        double steps = 0, far = 0;
        for (int t = 0; t < T; t += 3) {
            Values v(q.begin() + (size_t) t * kQueryRank, q.begin() + (size_t) (t + 1) * kQueryRank);
            norm_row(v.data(), kQueryRank, q_norm.data());
            for (int c = 0; c < kQueryRank; ++c) {
                steps = larger(steps, std::fabs(inner(t, c) - v[c]) / std::max(inner.s[((size_t) t * kQueryRank + c) / kUnit], 1e-30f));
                if (sparse) far = larger(far, std::max(0.0, std::fabs(bf16_value(wide[(size_t) t * kQueryRank + c]) - v[c]) - std::fabs(v[c]) * 0x1p-8));
            }
        }
        within(steps, 0.501, name + " inner queries, in steps"), within(far, 1e-6, name + " inner queries, BF16");
        expect(inner.same_row(kAlone, inner1, 0), name + " inner queries: a row alone has the same bits");
        // a head's
        const size_t lat = (size_t) heads * kLatent, groups = (size_t) heads * kKeyGroups, rope = (size_t) heads * kRope;
        const auto codes = host(all.q.codes, T * lat), codes1 = host(one.q.codes, lat);
        const auto scale = host(all.q.scale, T * groups), scale1 = host(one.q.scale, groups);
        const auto turned = host(all.q.turned, T * rope), turned1 = host(one.q.turned, rope);
        steps = far = 0;
        for (int h = 0; h < heads; h += heads > 2 ? 7 : 1) {
            std::vector<Values> rows;
            for (int r = 0; r < kHeadDim; ++r) rows.push_back(qb.row(h * kHeadDim + r));
            for (int t : kLooked) {
                Values v(kHeadDim);
                for (int r = 0; r < kHeadDim; ++r)
                    for (int c = 0; c < kQueryRank; ++c) v[r] += rows[r][c] * inner(t, c);
                for (int c = 0; c < kPlain; ++c) v[c] = bf16(v[c]);
                for (int i = 0; i < kRope / 2; ++i) {
                    double &a = v[kPlain + 2 * i], &b = v[kPlain + 2 * i + 1];
                    const double top = std::hypot(a, b);
                    turn(a, b, place_of(pos + t), i, sparse ? kThetaSparse : kThetaWindow);
                    const auto off = [&](int c, double want) { return std::fabs(bf16_value(turned[t * rope + (size_t) h * kRope + c]) - want) - std::fabs(want) * 0x1p-8; };
                    far = larger(far, std::max({0.0, off(2 * i, a), off(2 * i + 1, b)}) / top);
                }
                for (int r = 0; r < kLatent; r += g_small ? 3 : 1) {
                    double want = 0;
                    for (int c = 0; c < kPlain; ++c) want += kb(h * kLatent + r, c) * v[c];
                    const double s = 16.0 * scale[t * groups + (size_t) h * kKeyGroups + r / kKeyGroup];
                    steps = larger(steps, std::fabs(codes[t * lat + (size_t) h * kLatent + r] - want / s));
                }
            }
        }
        within(steps, 0.51, name + " queries, in steps"), within(far, 3e-6, name + " queries, turned");
        expect(same(codes, kAlone * lat, codes1, 0, lat) && same(scale, kAlone * groups, scale1, 0, groups) && same(turned, kAlone * rope, turned1, 0, rope),
               name + " queries: a row alone has the same bits");
        if (g_bench) {
            const int n = kChunk;
            Rows many(n, kEmbd, rng);
            const RopePos* places = places_from(pos, kChunk);
            const RowAngles angles{alloc<float>((size_t) n * kRope), alloc<float>((size_t) n * kRope)};
            const Opened o{alloc<float>((size_t) n * kQueryRank), alloc<float>((size_t) n * kKeyRow), nullptr, sparse ? alloc<float>((size_t) n * kIndexDim) : nullptr};
            uint16_t *sig = alloc<uint16_t>((size_t) n * cols), *b = sparse ? alloc<uint16_t>((size_t) n * kQueryRank) : nullptr;
            const Act8 in = blank(n, kQueryRank);
            const HeadQueries hq{alloc<int8_t>((size_t) n * lat), alloc<float>((size_t) n * groups), alloc<uint16_t>((size_t) n * rope)};
            bench(name + " T=2048", (double) (qa.bytes.size() + kv.bytes.size() + gate.bytes.size()),
                  [&] { prompt_open(l, sparse ? key.on : nullptr, gate.on, heads, many.on_b, many.on, n, o, sig, nullptr); }, 40);
            bench(name + " angles T=2048", 0, [&] { prompt_angles(places, n, angles, nullptr); }, 40);
            bench(name + " inner T=2048", 0, [&] { prompt_inner(l, o.q, n, in, b, nullptr); }, 40);
            bench(name + " queries T=2048", (double) (qb.bytes.size() + kb.bytes.size()), [&] { prompt_queries(w, heads, in, sparse ? angles.sparse : angles.window, n, hq, nullptr); }, 40);
        }
        release();
    }
}

// ---- the attention ----

/// Queries of any codes, as prompt_queries leaves them.
struct AnyQueries {
    int heads;
    std::vector<int8_t> codes;
    std::vector<float> scale;
    std::vector<uint16_t> turned;
    HeadQueries on;
    AnyQueries(int T, int heads, float size, Rng& rng) : heads(heads), codes((size_t) T * heads * kLatent), scale((size_t) T * heads * kKeyGroups), turned((size_t) T * heads * kRope) {
        std::uniform_real_distribution<float> s(0.5f * size, size);
        std::normal_distribution<double> d(0, 1);
        for (int8_t& c : codes) c = (int8_t) ((int) (rng() % 255) - 127);
        for (float& x : scale) x = s(rng);
        for (uint16_t& x : turned) x = bf16_bits(d(rng));
        on = {dev(codes), dev(scale), dev(turned)};
    }
    HeadQueries from(int t) const { return {on.codes + (size_t) t * heads * kLatent, on.scale + (size_t) t * heads * kKeyGroups, on.turned + (size_t) t * heads * kRope}; }
};
struct RowsOnHost {   // cached rows, as values
    std::vector<int8_t> latent;
    std::vector<uint16_t> scale, rope;
    RowsOnHost(const LatentRows& r, size_t first, size_t n) : latent(host(r.latent + first * kLatent, n * kLatent)), scale(host(r.scale + first * kKeyGroups, n * kKeyGroups)), rope(host(r.rope + first * kRope, n * kRope)) {}
    double value(size_t row, int c) const { return fp16((double) latent[row * kLatent + c] * f32_from_f16(scale[row * kKeyGroups + c / kKeyGroup])); }
    double turned(size_t row, int c) const { return bf16_value(rope[row * kRope + c]); }
};
/// Rounded values against what they are of, in steps. What rounds before them (an FP16 probability, a BF16 mean that is as good as a tie) moves a value by a small part
/// of a step at random, so the largest distance may pass a half; the mean square stays a uniform rounding's, 1/12. The root of n values' mean square
/// strays from the root of 1/12 by 0.129 / sqrt(n): four times that is allowed.
struct Steps {
    double worst = 0, square = 0;
    size_t n = 0;
    void add(double got, double want, float step) {
        const double e = std::fabs(got - want) / std::max(step, 1e-30f);
        worst = larger(worst, e), square += e * e, ++n;
    }
    void check(const std::string& name) const { within(worst, 0.75, name + ", in steps"), within(std::sqrt(square / (double) n), std::sqrt(1.0 / 12) + 4 * 0.129 / std::sqrt((double) n), name + ", their mean distance"); }
};
LatentRows blank_rows(size_t n) { return {alloc<int8_t>(n * kLatent), alloc<uint16_t>(n * kKeyGroups), alloc<uint16_t>(n * kRope)}; }
/// The rows that prompt_latents makes of kv, the first at position pos.
void check_latents(const std::string& name, const RowsOnHost& got, const std::vector<float>& kv, const std::vector<float>& norm, int pos, double theta) {
    double worst = 0, turned = 0;
    for (size_t t = 0; t < kv.size() / kKeyRow; t += 3) {
        Values x(kv.begin() + t * kKeyRow, kv.begin() + (t + 1) * kKeyRow);
        norm_row(x.data(), kLatent, norm.data());
        for (int c = 0; c < kLatent; ++c) worst = larger(worst, std::fabs(got.latent[t * kLatent + c] - x[c] / f32_from_f16(got.scale[t * kKeyGroups + c / kKeyGroup])));
        for (int i = 0; i < kRope / 2; ++i) {
            double &a = x[kLatent + 2 * i], &b = x[kLatent + 2 * i + 1];
            const double top = std::hypot(a, b);
            turn(a, b, place_of(pos + (int) t), i, theta);
            const auto off = [&](int c, double want) { return std::fabs(got.turned(t, c) - want) - std::fabs(want) * 0x1p-8; };
            turned = larger(turned, std::max({0.0, off(2 * i, a), off(2 * i + 1, b)}) / top);
        }
    }
    within(worst, 0.501, name + ": latents, in steps"), within(turned, 3e-6, name + ": and their turned values");
}
/// The mean of the latents of the cells that a query sees, by its probabilities, and the sink's; BF16.
Values mean_of(const AnyQueries& q, size_t at, const RowsOnHost& rows, const std::vector<size_t>& cells, float sink) {
    Values score;
    double top = sink, all = 0;
    for (const size_t p : cells) {
        double s = 0;
        for (int c = 0; c < kLatent; ++c)
            s += (double) q.codes[at * kLatent + c] * q.scale[at * kKeyGroups + c / kKeyGroup] * rows.latent[p * kLatent + c] * f32_from_f16(rows.scale[p * kKeyGroups + c / kKeyGroup]);
        double r = 0;
        for (int c = 0; c < kRope; ++c) r += bf16_value(q.turned[at * kRope + c]) * rows.turned(p, c);
        score.push_back(s + r / 16), top = std::max(top, score.back());
    }
    Values mean(kLatent);
    for (double& s : score) s = std::exp(s - top), all += s;
    all += std::exp(sink - top);
    for (size_t i = 0; i < cells.size(); ++i)
        for (int c = 0; c < kLatent; ++c) mean[c] += score[i] / all * rows.value(cells[i], c);
    for (double& v : mean) v = bf16(v);
    return mean;
}

void window_section() {
    Rng rng(16);
    const int heads = g_small ? 2 : kHeadsWide / kCards, cols = heads * kHeadDim, kAll = g_small ? 700 : 2600;
    Units vb(heads * kHeadDim, kLatent, 0.05, rng);
    const std::vector<float> kv_norm = floats(kLatent, 1, 0.2, rng), sinks = floats(heads, 1, 1, rng);
    LatentWeights l;
    l.kv_norm = dev(kv_norm);
    HeadWeights w;
    w.v_b = vb.on, w.sinks = dev(sinks);
    const std::vector<float> kv = floats((size_t) kAll * kKeyRow, 0, 2, rng);
    const AnyQueries q(kAll, heads, 2e-4f, rng);
    std::vector<uint16_t> open((size_t) kAll * cols);
    for (uint16_t& g : open) g = f16_from_f32((float) (rng() % 1000) / 999);
    const float* on_kv = dev(kv);
    const uint16_t* on_open = dev(open);
    const LatentRows rows = blank_rows(kWindowRows);
    // the same rows in runs of different lengths
    const auto run = [&](const std::vector<int>& lengths, WindowTile* ring, const Act8& out) {
        int pos = 0;
        for (const int n : lengths) {
            const Place* at = dev(std::vector<Place>{place_at(pos)});
            must(cudaMemsetAsync(rows.scale, 0x7f, (size_t) kWindowRows * kKeyGroups * 2));   // NaN: a scale nobody wrote must not be read
            prompt_window_open(ring, at, rows, nullptr);
            prompt_latents(l, false, on_kv + (size_t) pos * kKeyRow, at, places_from(pos, n), n, rows, nullptr);
            prompt_window(w, heads, q.from(pos), rows, on_open + (size_t) pos * cols, at, n, {out.q + (size_t) pos * cols, out.s + (size_t) pos * cols / kUnit, out.sum + (size_t) pos * cols / kUnit}, nullptr);
            prompt_window_close(rows, at, n, ring, nullptr);
            pos += n;
        }
    };
    WindowTile *ring = alloc<WindowTile>(kRing / kTileRows), *ring1 = alloc<WindowTile>(kRing / kTileRows);
    const Act8 out = blank(kAll, cols), out1 = blank(kAll, cols);
    run(g_small ? std::vector<int>{333, 1, 38, 328} : std::vector<int>{2048, 552}, ring, out);
    run(g_small ? std::vector<int>{kAll} : std::vector<int>{333, 1, 38, 1300, 7, 921}, ring1, out1);
    const Fetched y(out, kAll, cols), y1(out1, kAll, cols);
    expect(y.q == y1.q && y.s == y1.s && host(out.sum, (size_t) kAll * cols / kUnit) == host(out1.sum, (size_t) kAll * cols / kUnit), "window: a row has the same bits in any run");
    // where the rows are now
    const RowsOnHost all = [&] {
        const LatentRows r = blank_rows(kAll);
        for (int p = 0; p < kAll; p += kChunk) prompt_latents(l, true, on_kv + (size_t) p * kKeyRow, dev(std::vector<Place>{place_at(p)}), places_from(p, std::min(kAll - p, kChunk)), std::min(kAll - p, kChunk), r, nullptr);
        return RowsOnHost(r, 0, kAll);
    }();
    check_latents("window", all, kv, kv_norm, 0, kThetaSparse);
    Ring kept, kept1;
    kept.tiles = host(ring, kRing / kTileRows), kept1.tiles = host(ring1, kRing / kTileRows);
    bool ok = true, turns = true;
    for (int p = std::max(0, kAll - kRing); p < kAll; ++p) {
        Values a(kRope);
        for (int c = 0; c < kLatent; ++c)
            ok = ok && kept.code(p, c) == all.latent[(size_t) p * kLatent + c] && kept.turned(p, c) == kept.code(p, c) + 128 && kept1.code(p, c) == kept.code(p, c) && kept1.turned(p, c) == kept.turned(p, c) &&
                 kept.scale(p, c) == f32_from_f16(all.scale[(size_t) p * kKeyGroups + c / kKeyGroup]) && kept1.scale(p, c) == kept.scale(p, c);
        for (int i = 0; i < kRope / 2; ++i) {
            const float* const x = kv.data() + (size_t) p * kKeyRow + kLatent + 2 * i;
            double u = x[0], v = x[1];
            turn(u, v, place_of(p), i, kThetaWindow);
            turns = turns && std::fabs(bf16_value(kept.rope(p, 2 * i)) - u) <= std::fabs(u) * 0x1p-8 + 3e-6 * std::hypot(u, v) && std::fabs(bf16_value(kept.rope(p, 2 * i + 1)) - v) <= std::fabs(v) * 0x1p-8 + 3e-6 * std::hypot(u, v) &&
                    kept1.rope(p, 2 * i) == kept.rope(p, 2 * i) && kept1.rope(p, 2 * i + 1) == kept.rope(p, 2 * i + 1);
            a[2 * i] = u;
        }
    }
    expect(ok, "window: the ring has the last rows"), expect(turns, "window: and their turned values");
    // the values
    Steps values;
    RowsOnHost turned = all;
    for (int p = 0; p < kAll; ++p)
        for (int i = 0; i < kRope / 2; ++i) {
            const float* const x = kv.data() + (size_t) p * kKeyRow + kLatent + 2 * i;
            double u = x[0], v = x[1];
            turn(u, v, place_of(p), i, kThetaWindow);
            turned.rope[(size_t) p * kRope + 2 * i] = bf16_bits(u), turned.rope[(size_t) p * kRope + 2 * i + 1] = bf16_bits(v);
        }
    for (int t = 0; t < kAll; t += g_small ? 77 : 53) {
        const int h = t % heads;
        std::vector<size_t> cells;
        for (int p = std::max(0, t - kWindow + 1); p <= t; ++p) cells.push_back((size_t) p);
        const Values mean = mean_of(q, (size_t) t * heads + h, turned, cells, sinks[h]);
        for (int r = 0; r < kHeadDim; ++r) {
            double v = 0;
            for (int c = 0; c < kLatent; ++c) v += vb(h * kHeadDim + r, c) * mean[c];
            v *= f32_from_f16(open[(size_t) t * cols + h * kHeadDim + r]);
            const size_t col = (size_t) h * kHeadDim + r;
            values.add(y(t, (int) col), v, y.s[((size_t) t * cols + col) / kUnit]);
        }
    }
    values.check("window: values");
    const auto [least, most] = std::minmax_element(y.q.begin(), y.q.end());
    expect(*least < -100 && *most > 100, "window: there is something to compare");
    // --small shrinks the fixture to kAll=700, while the throughput probes use
    // kChunk=2048. Keep those probes out of the sanitizer-sized fixture so the
    // test checks kernel parity without indexing past its deliberately small
    // host vectors.
    if (g_bench && !g_small) {
        const Place* at = dev(std::vector<Place>{place_at(4096)});
        const RopePos* places = places_from(4096, kChunk);
        const Act8 to = blank(kChunk, cols);
        bench("window latents T=2048", 0, [&] { prompt_latents(l, false, on_kv, at, places, kChunk, rows, nullptr); }, 40);
        bench("window ring T=2048", 0, [&] { prompt_window_open(ring, at, rows, nullptr), prompt_window_close(rows, at, kChunk, ring, nullptr); }, 40);
        bench("window T=2048", (double) vb.bytes.size(), [&] { prompt_window(w, heads, q.on, rows, on_open, at, kChunk, to, nullptr); }, 40);
    }
    release();
}

double pool_code(const std::vector<PoolTile>& t, int n, int c) {
    const PoolTile& at = t[(size_t) n / kTileRows];
    return (double) at.keys[c / 32][4 * (n % 8) + c % 32 / 8][c % 8 / 4 * 8 + n % 16 / 8 * 4 + c % 4] * at.scale[c / 64][n % 16];
}

void sparse_section() {
    Rng rng(17);
    const int heads = kHeadsSparse / kCards, cols = heads * kHeadDim, kPositions = g_small ? 4096 : 40960;
    Units vb(heads * kHeadDim, kLatent, 0.05, rng), query(kIndexHeads * kIndexDim, kQueryRank, 0.03, rng), pool_value(kIndexDim, kIndexDim, 0.08, rng), pool_gate(kIndexDim, kIndexDim, 0.08, rng);
    const std::vector<float> kv_norm = floats(kLatent, 1, 0.2, rng), sinks = floats(heads, 1, 1, rng), key_norm = floats(kIndexDim, 1, 0.2, rng), pool_norm = floats(kIndexDim, 1, 0.2, rng),
                             proj = floats((size_t) kIndexHeads * kEmbd, 0.01, 0.03, rng), place = floats((size_t) kPool * kIndexDim, 0, 0.5, rng);
    LatentWeights l;
    l.kv_norm = dev(kv_norm);
    HeadWeights w;
    w.v_b = vb.on, w.sinks = dev(sinks);
    IndexWeights x;
    x.query = query.on, x.value = pool_value.on, x.gate = pool_gate.on, x.key_norm = dev(key_norm), x.norm = dev(pool_norm), x.weight = dev(proj), x.place = dev(place);
    // rows of any codes before the run
    std::vector<int8_t> latent((size_t) kPositions * kLatent);
    std::vector<uint16_t> scale((size_t) kPositions * kKeyGroups), rope((size_t) kPositions * kRope);
    std::vector<PoolTile> pools((size_t) kPositions / (kPool * kTileRows));
    std::uniform_real_distribution<float> size(0.01f, 0.03f);
    std::normal_distribution<double> d(0, 1);
    for (int8_t& v : latent) v = (int8_t) ((int) (rng() % 255) - 127);
    for (uint16_t& v : scale) v = f16_from_f32(size(rng));
    for (uint16_t& v : rope) v = bf16_bits(d(rng));
    for (PoolTile& t : pools) {
        for (auto& a : t.keys) for (auto& b : a) for (int8_t& v : b) v = (int8_t) ((int) (rng() % 255) - 127);
        for (auto& a : t.scale) for (float& v : a) v = size(rng);
    }
    const auto on_card = [&](const std::vector<float>& tail) {
        SparseCache c;
        c.latent = dev(latent), c.scale = dev(scale), c.rope = dev(rope), c.pools = dev(pools), c.tail = dev(tail);
        return c;
    };
    const auto work = [&](int T) {
        PromptSparse k;
        k.key = alloc<uint16_t>((size_t) T * kIndexDim), k.own = alloc<float>((size_t) T * 2 * kIndexDim);
        k.k.index = alloc<int8_t>((size_t) T * kIndexHeads * kIndexDim), k.k.index_scale = alloc<float>((size_t) T * kIndexHeads * kIndexDim / 32), k.k.index_weight = alloc<float>((size_t) T * kIndexHeads);
        k.k.pools = kPositions / kPool, k.k.scores = alloc<float>((size_t) kScoreRows * k.k.pools), k.k.picked = alloc<int32_t>((size_t) T * (kPools + 1));
        k.read = alloc<uint32_t>((size_t) prompt_unions(T) * kMostTogether), k.many = alloc<int32_t>(prompt_unions(T)), k.means = alloc<uint16_t>((size_t) T * heads * kLatent);
        return k;
    };
    struct Case { int pos; std::vector<int> runs; };
    const std::vector<Case> cases = g_small ? std::vector<Case>{{0, {16, 3}}, {2043, {5, 24, 42}}, {3501, {3, 200}}} : std::vector<Case>{{0, {1024, 1016, 8}}, {2043, {5, 24, 271}}, {30001, {7, 960, 1080}}};
    for (const Case& now : cases) {
        const int pos = now.pos, T = std::accumulate(now.runs.begin(), now.runs.end(), 0);
        const std::string name = "sparse at " + std::to_string(pos) + ", T=" + std::to_string(T);
        const size_t kept = g_memory.size();
        const Rows inner(T, kQueryRank, rng), rows(T, kEmbd, rng);
        const std::vector<float> kv = floats((size_t) T * kKeyRow, 0, 2, rng), key = floats((size_t) T * kIndexDim, 0, 2, rng), tail = floats((size_t) kTail * 2 * kIndexDim, 0, 1, rng);
        const AnyQueries q(T, heads, 2e-4f, rng);
        std::vector<uint16_t> open((size_t) T * cols);
        for (uint16_t& g : open) g = f16_from_f32((float) (rng() % 1000) / 999);
        const float *on_kv = dev(kv), *on_key = dev(key);
        const uint16_t* on_open = dev(open);
        const Act8 out = blank(T, cols), out1 = blank(T, cols);
        const SparseCache c = on_card(tail), c1 = on_card(tail);
        const PromptSparse k = work(T), k1 = work(T);
        const auto run = [&](int first, int n, const SparseCache& c, const PromptSparse& k, const Act8& out) {
            const Place* at = dev(std::vector<Place>{place_at(pos + first)});
            const RopePos* places = places_from(pos + first, n);
            prompt_latents(l, true, on_kv + (size_t) first * kKeyRow, at, places, n, c, nullptr);
            prompt_index(x, inner.on_b + (size_t) first * kQueryRank, rows.on_b + (size_t) first * kEmbd, on_key + (size_t) first * kIndexDim, at, places, angles_from(pos + first, n, true), n, c, k, nullptr);
            prompt_choose(at, n, c, k, nullptr);
            prompt_sparse(w, heads, q.from(first), c, at, n, k, nullptr);
            prompt_values(w, heads, on_open + (size_t) first * cols, n, k, {out.q + (size_t) first * cols, out.s + (size_t) first * cols / kUnit, out.sum + (size_t) first * cols / kUnit}, nullptr);
        };
        run(0, T, c, k, out);
        const Fetched y(out, T, cols);
        for (int at = 0, i = 0; i < (int) now.runs.size(); at += now.runs[i++]) run(at, now.runs[i], c1, k1, out1);
        // Exercise the opt-in BasinKV layout with a prompt that crosses the
        // resident prefix.  The mapped suffix is initialized with the same
        // cache image as the all-device reference, then both paths must leave
        // identical attention output bits.
        if (pos + T > kPositions / 2) {
            const int near = (kPositions / 2) / (kPool * kTileRows) * (kPool * kTileRows);
            BasinKV layout{nullptr, near, kPositions};
            void* host_backing = nullptr;
            void* mapped = nullptr;
            must(cudaHostAlloc(&host_backing, layout.cold_bytes(), cudaHostAllocMapped | cudaHostAllocPortable));
            must(cudaHostGetDevicePointer(&mapped, host_backing, 0));
            const size_t cold = (size_t) kPositions - near;
            const size_t scale_off = cold * kLatent;
            const size_t rope_off = scale_off + cold * kKeyGroups * sizeof(uint16_t);
            const size_t pool_off = rope_off + cold * kRope * sizeof(uint16_t);
            std::memcpy(mapped, latent.data() + (size_t) near * kLatent, cold * kLatent);
            std::memcpy((uint8_t*) mapped + scale_off, scale.data() + (size_t) near * kKeyGroups, cold * kKeyGroups * sizeof(uint16_t));
            std::memcpy((uint8_t*) mapped + rope_off, rope.data() + (size_t) near * kRope, cold * kRope * sizeof(uint16_t));
            const size_t first_pool = (size_t) near / (kPool * kTileRows);
            std::memcpy((uint8_t*) mapped + pool_off, pools.data() + first_pool, (pools.size() - first_pool) * sizeof(PoolTile));
            SparseCache basin;
            basin.latent = alloc<int8_t>((size_t) near * kLatent);
            basin.scale = alloc<uint16_t>((size_t) near * kKeyGroups);
            basin.rope = alloc<uint16_t>((size_t) near * kRope);
            basin.pools = alloc<PoolTile>(first_pool);
            basin.tail = dev(tail);
            basin.basin = {static_cast<uint8_t*>(mapped), near, kPositions};
            must(cudaMemcpy(basin.latent, latent.data(), (size_t) near * kLatent, cudaMemcpyHostToDevice));
            must(cudaMemcpy(basin.scale, scale.data(), (size_t) near * kKeyGroups * sizeof(uint16_t), cudaMemcpyHostToDevice));
            must(cudaMemcpy(basin.rope, rope.data(), (size_t) near * kRope * sizeof(uint16_t), cudaMemcpyHostToDevice));
            must(cudaMemcpy(basin.pools, pools.data(), first_pool * sizeof(PoolTile), cudaMemcpyHostToDevice));
            const PromptSparse kb = work(T);
            const Act8 outb = blank(T, cols);
            run(0, T, basin, kb, outb);
            expect(host(out.sum, (size_t) T * cols / kUnit) == host(outb.sum, (size_t) T * cols / kUnit) &&
                       host(out.q, (size_t) T * cols) == host(outb.q, (size_t) T * cols) &&
                       host(out.s, (size_t) T * cols / kUnit) == host(outb.s, (size_t) T * cols / kUnit),
                   name + ": BasinKV mapped suffix matches resident cache");
            must(cudaFreeHost(host_backing));
        }
        {
            const SparseCache c2 = on_card(tail);
            prompt_index(x, nullptr, nullptr, on_key, dev(std::vector<Place>{place_at(pos)}), places_from(pos, T), nullptr, T, c2, k1, nullptr);
            expect(host(c2.tail, tail.size()) == host(c.tail, tail.size()) && std::memcmp(host(c2.pools, pools.size()).data(), host(c.pools, pools.size()).data(), pools.size() * sizeof(PoolTile)) == 0,
                   name + ": the pools without the queries");
        }
        const Fetched y1(out1, T, cols);
        const auto latents = host(c.latent, latent.size());
        const auto keys = host(c.pools, pools.size());
        const auto tails = host(c.tail, tail.size());
        expect(y.q == y1.q && y.s == y1.s && host(out.sum, (size_t) T * cols / kUnit) == host(out1.sum, (size_t) T * cols / kUnit), name + ": runs that end at a multiple of eight have the same bits");
        expect(latents == host(c1.latent, latent.size()) && host(c.scale, scale.size()) == host(c1.scale, scale.size()) && host(c.rope, rope.size()) == host(c1.rope, rope.size()) && tails == host(c1.tail, tail.size()) &&
                   std::memcmp(keys.data(), host(c1.pools, pools.size()).data(), keys.size() * sizeof(PoolTile)) == 0,
               name + ": and leave the same cache");
        expect(same(latents, 0, latent, 0, (size_t) pos * kLatent) && same(latents, (size_t) (pos + T) * kLatent, latent, (size_t) (pos + T) * kLatent, latent.size() - (size_t) (pos + T) * kLatent),
               name + ": the cache's other rows stay");
        check_latents(name, RowsOnHost({c.latent, c.scale, c.rope}, (size_t) pos, (size_t) T), kv, kv_norm, pos, kThetaSparse);
        // the rows' values and gates, the cache's last ones, the pools that they complete
        const auto own = host(k.own, (size_t) T * 2 * kIndexDim);
        const auto normed = host(k.key, (size_t) T * kIndexDim);
        std::vector<Values> want((size_t) T, Values(2 * kIndexDim));
        double worst = 0, off = 0;
        for (int t = 0; t < T; ++t) {
            if (t >= 64 && t < T - kTail && t % 41) continue;
            Values v(key.begin() + (size_t) t * kIndexDim, key.begin() + (size_t) (t + 1) * kIndexDim);
            norm_row(v.data(), kIndexDim, key_norm.data());
            for (int j = 0; j < kIndexDim; ++j) {
                const double have = bf16_value(normed[(size_t) t * kIndexDim + j]);
                off = larger(off, std::fabs(have - v[j]) - std::fabs(v[j]) * 0x1p-8), v[j] = have;
            }
            for (int r = 0; r < kIndexDim; ++r) {
                want[t][kIndexDim + r] = place[(size_t) ((pos + t) % kPool) * kIndexDim + r];
                for (int j = 0; j < kIndexDim; ++j) want[t][r] += pool_value(r, j) * v[j], want[t][kIndexDim + r] += pool_gate(r, j) * v[j];
            }
            for (int r = 0; r < 2 * kIndexDim; ++r) worst = larger(worst, std::fabs(own[((size_t) t * 2) * kIndexDim + r] - want[t][r]));
        }
        within(off, 1e-6, name + ": the rows' keys, but for their rounding"), within(worst, 1e-5, name + ": the rows' values and gates");
        bool last = true;
        for (int p = std::max(0, pos + T - kTail); p < pos + T; ++p)
            last = last && (p < pos ? same(tails, (size_t) (p % kTail) * 2 * kIndexDim, tail, (size_t) (p % kTail) * 2 * kIndexDim, 2 * kIndexDim) : same(tails, (size_t) (p % kTail) * 2 * kIndexDim, own, (size_t) (p - pos) * 2 * kIndexDim, 2 * kIndexDim));
        expect(last, name + ": the cache has the last ones");
        double ek = 0;
        bool others = true;
        for (int n = 0; n < kPositions / kPool; ++n) {
            if (n < pos / kPool || n >= (pos + T) / kPool) {
                for (int j = 0; j < kIndexDim; ++j) others = others && pool_code(keys, n, j) == pool_code(pools, n, j);
                continue;
            }
            Values v((size_t) kIndexDim);
            for (int r = 0; r < kIndexDim; ++r) {
                double all = 0;
                for (int j = 0; j < kPool; ++j) {
                    const int p = n * kPool + j;
                    const auto of = [&](int half) { return (double) (p >= pos ? own[(size_t) (p - pos) * 2 * kIndexDim + half * kIndexDim + r] : tail[(size_t) (p % kTail) * 2 * kIndexDim + half * kIndexDim + r]); };
                    all += std::exp(of(1)), v[r] += std::exp(of(1)) * of(0);
                }
                v[r] /= all;
            }
            norm_row(v.data(), kIndexDim, pool_norm.data());
            for (int i = 0; i < 32; ++i) turn(v[64 + 2 * i], v[65 + 2 * i], place_of(n * kPool), i, kThetaSparse);
            for (int j = 0; j < kIndexDim; ++j) ek = larger(ek, std::fabs(pool_code(keys, n, j) - v[j]) / keys[(size_t) n / 16].scale[j / 64][n % 16]);
        }
        within(ek, 0.501, name + ": the new pools' keys, in steps"), expect(others, name + ": the other pools stay");
        // the indexer's queries and weights, the choice
        const auto iq = host(k.k.index, (size_t) T * kIndexHeads * kIndexDim);
        const auto is = host(k.k.index_scale, (size_t) T * kIndexHeads * kIndexDim / 32), iw = host(k.k.index_weight, (size_t) T * kIndexHeads), scores = host(k.k.scores, (size_t) kScoreRows * k.k.pools);
        const auto picked = host(k.k.picked, (size_t) T * (kPools + 1));
        double eq = 0, ew = 0, es = 0;
        bool picks = true, chosen = false;
        for (int t = 0; t < T; ++t) {
            const int before = (pos + t) / kPool, batch = (T - 1) / kScoreRows * kScoreRows;   // the scores of the last ones are there
            if (t % 31 == 0 || t == T - 1)
                for (int h = 0; h < kIndexHeads; h += t % 5 ? 7 : 1) {
                    Values v((size_t) kIndexDim);
                    for (int r = 0; r < kIndexDim; ++r)
                        for (int j = 0; j < kQueryRank; ++j) v[r] += query(h * kIndexDim + r, j) * inner.wide(t, j);
                    for (int i = 0; i < 32; ++i) turn(v[64 + 2 * i], v[65 + 2 * i], place_of(pos + t), i, kThetaSparse);
                    for (int r = 0; r < kIndexDim; ++r) {
                        const double s = is[((size_t) t * kIndexHeads + h) * 4 + r / 32];
                        eq = larger(eq, std::fabs(iq[((size_t) t * kIndexHeads + h) * kIndexDim + r] * s - v[r]) / s);
                    }
                    Sum s;
                    for (int j = 0; j < kEmbd; ++j) s.add(proj[(size_t) h * kEmbd + j] / std::sqrt(2048.0), rows.wide(t, j));
                    ew = larger(ew, s.error(iw[(size_t) t * kIndexHeads + h]));
                }
            const int32_t* const have = picked.data() + (size_t) t * (kPools + 1);
            std::vector<int> order((size_t) before);
            std::iota(order.begin(), order.end(), 0);
            if (before >= kPools) {
                // of the last rows by their scores, of a few of the others by the exact ones, where a choice may only differ among equals
                const bool there = t >= batch;
                if (!there && t % 97) continue;
                chosen = true;
                std::vector<double> exact((size_t) before);
                if (!there || t % 9 == 0)
                    for (int n = 0; n < before; n += there ? 37 : 1) {
                        Sum s;
                        for (int h = 0; h < kIndexHeads; ++h) {
                            Sum dot;
                            for (int j = 0; j < kIndexDim; ++j) dot.add(pool_code(keys, n, j), iq[((size_t) t * kIndexHeads + h) * kIndexDim + j] * (double) is[((size_t) t * kIndexHeads + h) * 4 + j / 32]);
                            const double weight = iw[(size_t) t * kIndexHeads + h];
                            s.v += weight * std::max(dot.v, 0.0), s.size += std::fabs(weight) * dot.size;
                        }
                        exact[n] = s.v;
                        if (there) es = larger(es, s.error(scores[(size_t) (t - batch) * k.k.pools + n]));
                    }
                if (!there) {
                    std::vector<char> in((size_t) before + 1);
                    for (int i = 0; i < have[0]; ++i) in[(size_t) have[1 + i]] = 1;
                    double least = INFINITY, most = -INFINITY, top = 0;
                    for (int n = 0; n < before; ++n) (in[n] ? least = std::min(least, exact[n]) : most = std::max(most, exact[n])), top = std::max(top, std::fabs(exact[n]));
                    picks = picks && have[0] == kPools && have[kPools] == before && std::is_sorted(have + 1, have + 1 + kPools) && least >= most - 1e-5 * top;
                    continue;
                }
                const float* const s = scores.data() + (size_t) (t - batch) * k.k.pools;
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] > s[b]; });
                order.resize((size_t) kPools - 1);
                std::sort(order.begin(), order.end());
            }
            order.push_back(before);
            picks = picks && have[0] == (int) order.size() && std::equal(order.begin(), order.end(), have + 1);
        }
        within(eq, 0.51, name + ": the indexer's queries, in steps"), within(ew, 1e-6, name + ": its weights"), within(es, 1e-6, name + ": the pools' scores");
        expect(picks && chosen == (pos + T > kPools * kPool + kPool), name + ": the best pools, ascending, and the row's own");
        // what rows read together
        const auto many = host(k.many, prompt_unions(T));
        const auto read = host(k.read, (size_t) prompt_unions(T) * kMostTogether);
        bool together = true;
        for (int g = 0; g < prompt_unions(T); ++g) {
            const int first = (pos / kTogether + g) * kTogether;
            std::map<int, uint32_t> all;
            for (int row = std::max(first, pos); row < std::min(first + kTogether, pos + T); ++row) {
                const int32_t* const have = picked.data() + (size_t) (row - pos) * (kPools + 1);
                for (int i = 0; i < have[0]; ++i) all[have[1 + i]] |= 1u << (row - first);
            }
            together = together && many[g] == (int) all.size();
            size_t i = (size_t) g * kMostTogether;
            for (const auto& [pool, who] : all) together = together && read[i++] == ((uint32_t) pool << 8 | who);
        }
        expect(together, name + ": the pools that rows read together");
        // the values
        const RowsOnHost all({c.latent, c.scale, c.rope}, 0, (size_t) (pos + T));
        Steps values;
        for (int t = 0; t < T; t += T < 100 ? 7 : 83) {
            const int h = t % heads;
            std::vector<size_t> cells;
            const int32_t* const have = picked.data() + (size_t) t * (kPools + 1);
            for (int n = 0; n < have[0] * kPool; ++n)
                if (const int p = have[1 + n / kPool] * kPool + n % kPool; p <= pos + t) cells.push_back((size_t) p);
            const Values mean = mean_of(q, (size_t) t * heads + h, all, cells, sinks[h]);
            for (int r = 0; r < kHeadDim; ++r) {
                const size_t col = (size_t) h * kHeadDim + r;
                double v = 0;
                for (int j = 0; j < kLatent; ++j) v += vb((int) col, j) * mean[j];
                values.add(y(t, (int) col), v * f32_from_f16(open[(size_t) t * cols + col]), y.s[((size_t) t * cols + col) / kUnit]);
            }
        }
        values.check(name + ": values");
        const auto [least, most] = std::minmax_element(y.q.begin(), y.q.end());
        expect(*least < -100 && *most > 100, name + ": there is something to compare");
        if (g_bench && T >= 2000) {
            const Place* at = dev(std::vector<Place>{place_at(pos)});
            const RopePos* places = places_from(pos, T);
            const float* angles = angles_from(pos, T, true);
            const std::string end = " at " + std::to_string(pos) + " T=" + std::to_string(T);
            bench("prompt index" + end, 0, [&] { prompt_index(x, inner.on_b, rows.on_b, on_key, at, places, angles, T, c, k, nullptr); }, 40);
            bench("prompt choose" + end, 0, [&] { prompt_choose(at, T, c, k, nullptr); }, 40);
            bench("prompt sparse" + end, 0, [&] { prompt_sparse(w, heads, q.on, c, at, T, k, nullptr); }, 40);
            bench("prompt values" + end, 0, [&] { prompt_values(w, heads, on_open, T, k, out, nullptr); }, 40);
        }
        while (g_memory.size() > kept) must(cudaFree(g_memory.back())), g_memory.pop_back();
    }
    release();
}

/// Checks an output of [T][kEmbd] FP16 values, and one row's bits against its launch alone.
void check_own(const std::string& name, const uint16_t* own, const uint16_t* alone, const std::function<Sum(int, int)>& want, int step) {
    const auto y = host(own, (size_t) kSome * kEmbd), z = host(alone, (size_t) kEmbd);
    double worst = 0;
    for (int t : kLooked)
        for (int r = 0; r < kEmbd; r += step) {
            const Sum s = want(t, r);
            worst = larger(worst, beyond16(f32_from_f16(y[(size_t) t * kEmbd + r]), s.v) / std::max(s.size, 1e-30));
        }
    within(worst, 2e-6, name);
    expect(same(y, (size_t) kAlone * kEmbd, z, 0, kEmbd), name + ": a row alone has the same bits");
}

void out_section() {
    for (const int type : {iqt::IQ4_XS, iqt::Q4_K}) {
        Rng rng(12);
        const int heads = type == iqt::Q4_K ? 16 : 32, cols = heads * kHeadDim, T = kSome;
        Matrix w(type, kEmbd, cols, rng);
        Rows x(T, cols, rng);
        uint16_t *own = alloc<uint16_t>((size_t) T * kEmbd), *alone = alloc<uint16_t>(kEmbd);
        prompt_attention_out(w.on, heads, x.on, T, own, nullptr);
        prompt_attention_out(w.on, heads, x.from(kAlone), 1, alone, nullptr);
        std::vector<Values> rows((size_t) kEmbd);
        const int step = g_small ? 61 : 17;
        for (int r = 0; r < kEmbd; r += step) rows[r] = w.row(r);
        const std::string name = "out " + std::to_string(type) + ", " + std::to_string(heads) + " heads";
        check_own(name, own, alone, [&](int t, int r) {
            Sum s;
            for (int c = 0; c < cols; ++c) s.add(rows[r][c], x.code(t, c));
            return s;
        }, step);
        if (g_bench) {
            Rows many(kChunk, cols, rng);
            uint16_t* to = alloc<uint16_t>((size_t) kChunk * kEmbd);
            bench(name + " T=2048", (double) w.bytes.size(), [&] { prompt_attention_out(w.on, heads, many.on, kChunk, to, nullptr); }, 40);
        }
        release();
    }
}

void dense_section() {
    Rng rng(13);
    constexpr int kHidden = kDenseFf / 2;
    const int T = kSome;
    Units gate(kHidden, kEmbd, 0.02, rng), up(kHidden, kEmbd, 0.02, rng), down(kEmbd, kHidden, 0.02, rng);
    Rows x(T, kEmbd, rng);
    const DenseWeights w{gate.on, up.on, down.on};
    uint16_t *hidden = alloc<uint16_t>((size_t) T * kHidden), *lone = alloc<uint16_t>(kHidden), *own = alloc<uint16_t>((size_t) T * kEmbd), *alone = alloc<uint16_t>(kEmbd);
    prompt_dense(w, x.on_b, T, hidden, own, nullptr);
    prompt_dense(w, x.on_b + (size_t) kAlone * kEmbd, 1, lone, alone, nullptr);
    const auto h = host(hidden, (size_t) T * kHidden);
    double worst = 0;
    for (int t : kLooked)
        for (int r = 0; r < kHidden; r += g_small ? 53 : 3) {
            Sum g, u;
            for (int c = 0; c < kEmbd; ++c) g.add(gate(r, c), x.wide(t, c)), u.add(up(r, c), x.wide(t, c));
            const double want = silu(g.v) * u.v;
            worst = larger(worst, std::max(0.0, std::fabs(bf16_value(h[(size_t) t * kHidden + r]) - want) - std::fabs(want) * 0x1p-8) / (g.size * u.size));
        }
    within(worst, 1e-6, "dense in");
    check_own("dense out", own, alone, [&](int t, int r) {
        Sum s;
        for (int c = 0; c < kHidden; ++c) s.add(down(r, c), bf16_value(h[(size_t) t * kHidden + c]));
        return s;
    }, g_small ? 61 : 5);
    if (g_bench) {
        Rows many(kChunk, kEmbd, rng);
        uint16_t *mid = alloc<uint16_t>((size_t) kChunk * kHidden), *to = alloc<uint16_t>((size_t) kChunk * kEmbd);
        bench("dense T=2048", (double) (gate.bytes.size() + up.bytes.size() + down.bytes.size()), [&] { prompt_dense(w, many.on_b, kChunk, mid, to, nullptr); }, 40);
    }
    release();
}

/// Words as a window's row finds them, of FP16 values here.
std::vector<uint32_t> words_of(const uint16_t* v, size_t n) {
    std::vector<uint32_t> w(n / 2);
    for (size_t i = 0; i < w.size(); ++i) w[i] = filled(v[2 * i] | (uint32_t) v[2 * i + 1] << 16);
    return w;
}
struct Launch {   // what the stream kernels need of their own
    float* sums = alloc<float>(kStreamFloats);
    uint32_t* arrived = alloc<uint32_t>(kStreamCounts);
};

/// The rows of a prompt against FP64, within a window's bounds, and with the same bits wherever they are in it.
void streams_section() {
    Rng rng(14);
    const int T = 2 * kStreamChains + 5, kFrom = 7;    // the second prompt has the first one's rows from kFrom on
    const size_t kRow = (size_t) kStreams * kEmbd;
    MixOnBoth mix(kMixes, rng);
    const std::vector<float> norm = floats(kEmbd, 1, 0.2, rng), post_norm = floats(kEmbd, 0.5, 0.2, rng);
    const Launch own;
    const auto reads = [&](int rows) {
        Read r;
        r.mix = mix.on, r.mixes = kMixes, r.norm = dev(norm), r.b = alloc<uint16_t>((size_t) rows * kEmbd), r.q = blank(rows, kEmbd);
        return r;
    };
    constexpr int kTokens = 8, kFirst = kVocab / 2;
    std::vector<uint16_t> embd((size_t) 2 * kTokens * kEmbd);
    std::normal_distribution<double> d(0, 0.05);
    for (uint16_t& e : embd) e = bf16_bits(d(rng));
    std::vector<int32_t> tokens((size_t) T);
    for (int32_t& t : tokens) t = (int32_t) (rng() % kTokens) + (rng() & 1 ? kFirst : 0);
    float *h = alloc<float>(T * kRow), *post = alloc<float>((size_t) T * kStreams);
    float *h2 = alloc<float>(T * kRow), *post2 = alloc<float>((size_t) T * kStreams);
    const std::vector<int> looked = g_small ? std::vector<int>{0, kStreamChains, T - 1} : [&] {
        std::vector<int> v((size_t) T);
        for (int t = 0; t < T; ++t) v[t] = t;
        return v;
    }();
    const Read all = reads(T), rest = reads(T);
    const auto check = [&](const std::string& name, const std::function<void(int, Values&)>& streams_of, const std::function<void()>& again) {
        const auto y = host(h, T * kRow), p = host(post, (size_t) T * kStreams), sum = host(all.q.sum, (size_t) T * kEmbd / kUnit);
        const auto b = host(all.b, (size_t) T * kEmbd);
        const Fetched q(all.q, T, kEmbd);
        double ey = 0, ep = 0, eb = 0, eq = 0, es = 0;
        for (int t : looked) {
            Values want(kRow), x;
            double take[kStreams];
            streams_of(t, want), mix.read(want, norm, x, take);
            const double top = spread(want), wide = spread(x);
            for (size_t i = 0; i < kRow; ++i) ey = larger(ey, std::fabs(y[t * kRow + i] - want[i]) / top);
            for (int i = 0; i < kStreams; ++i) ep = larger(ep, std::fabs(p[(size_t) t * kStreams + i] - take[i]));
            for (int c = 0; c < kEmbd; ++c) {
                eb = larger(eb, std::max(0.0, std::fabs(bf16_value(b[(size_t) t * kEmbd + c]) - x[c]) - std::fabs(x[c]) * 0x1p-8) / wide);
                eq = larger(eq, std::fabs(q(t, c) - x[c]) / std::max(q.s[((size_t) t * kEmbd + c) / kUnit], 1e-30f));
            }
            for (int i = 0; i < kEmbd / kUnit; ++i) {
                int codes = 0;
                for (int c = 0; c < kUnit; ++c) codes += q.q[(size_t) t * kEmbd + i * kUnit + c];
                es = larger(es, std::fabs(sum[(size_t) t * kEmbd / kUnit + i] - codes * q.s[(size_t) t * kEmbd / kUnit + i]) / std::max(q.s[(size_t) t * kEmbd / kUnit + i], 1e-30f));
            }
        }
        within(ey, 1e-6, name + ": the streams"), within(eb, 1e-5, name + ": BF16 rows"), within(eq, 0.501, name + ": int8 rows, in steps");
        within(ep, 1e-5, name + ": takes"), within(es, 1e-3, name + ": the codes' sums, in steps");
        expect(all_zero(host(own.arrived, kStreamCounts)) && *g_abort == 0, name + ": the counts are empty again");
        again();
        const auto y2 = host(h2, T * kRow), p2 = host(post2, (size_t) T * kStreams), sum2 = host(rest.q.sum, (size_t) T * kEmbd / kUnit);
        const auto b2 = host(rest.b, (size_t) T * kEmbd);
        const Fetched q2(rest.q, T, kEmbd);
        const size_t n = T - kFrom;
        expect(same(y, kFrom * kRow, y2, 0, n * kRow) && same(p, (size_t) kFrom * kStreams, p2, 0, n * kStreams) && same(b, (size_t) kFrom * kEmbd, b2, 0, n * kEmbd) &&
                   same(q.q, (size_t) kFrom * kEmbd, q2.q, 0, n * kEmbd) && same(q.s, (size_t) kFrom * kEmbd / kUnit, q2.s, 0, n * kEmbd / kUnit) &&
                   same(sum, (size_t) kFrom * kEmbd / kUnit, sum2, 0, n * kEmbd / kUnit),
               name + ": the same bits at other places");
        expect(all_zero(host(own.arrived, kStreamCounts)) && *g_abort == 0, name + ": the counts are empty again");
        double size = 0;
        for (float v : y) size += std::fabs(v);
        expect(size > 0, name + ": there is something to compare");
    };
    Update u;
    u.tokens = dev(tokens), u.first = kFirst, u.embd = dev(std::vector<uint16_t>(embd.begin() + kTokens * kEmbd, embd.end())), u.embd_other = dev(embd);
    streams(h, post, u, all, T, own.sums, own.arrived, g_abort, nullptr);
    check("streams from tokens", [&](int t, Values& want) {
        const uint16_t* const from = embd.data() + (size_t) (tokens[t] < kFirst ? tokens[t] : tokens[t] - kFirst + kTokens) * kEmbd;
        for (size_t i = 0; i < kRow; ++i) want[i] = bf16_value(from[i % kEmbd]);
    }, [&] {
        Update v = u;
        v.tokens = u.tokens + kFrom;
        streams(h2, post2, v, rest, T - kFrom, own.sums, own.arrived, g_abort, nullptr);
    });
    const Output out(T, rng);
    std::vector<uint16_t> other((size_t) T * kEmbd);
    for (size_t i = 0; i < other.size(); ++i) other[i] = (uint16_t) (~out.words[i / 2] >> (16 * (i & 1)));
    const auto before = host(h, T * kRow), posts = host(post, (size_t) T * kStreams);
    Update v;
    v.own = dev(out.own), v.other = dev(other), v.norm = dev(post_norm);
    streams(h, post, v, all, T, own.sums, own.arrived, g_abort, nullptr);
    check("streams and an output", [&](int t, Values& want) {
        std::copy_n(before.begin() + t * kRow, kRow, want.begin());
        add_output(want, out.sum[t], post_norm, posts.data() + (size_t) t * kStreams);
    }, [&] {
        must(cudaMemcpy(h2, before.data() + kFrom * kRow, (T - kFrom) * kRow * 4, cudaMemcpyHostToDevice));
        must(cudaMemcpy(post2, posts.data() + (size_t) kFrom * kStreams, (size_t) (T - kFrom) * kStreams * 4, cudaMemcpyHostToDevice));
        Update a = v;
        a.own = v.own + (size_t) kFrom * kEmbd, a.other = v.other + (size_t) kFrom * kEmbd;
        streams(h2, post2, a, rest, T - kFrom, own.sums, own.arrived, g_abort, nullptr);
    });
    if (g_bench) {
        const size_t n = kChunk;
        float *hh = alloc<float>(n * kRow), *pp = alloc<float>(n * kStreams);
        Update a = v;
        a.own = alloc<uint16_t>(n * kEmbd), a.other = alloc<uint16_t>(n * kEmbd);
        const Read r = reads(kChunk);
        bench("streams T=2048", (double) n * (2 * kRow * 4 + 4 * kEmbd), [&] { streams(hh, pp, a, r, kChunk, own.sums, own.arrived, g_abort, nullptr); }, 40);
    }
    release();
}

void engram_section() {
    Rng rng(15);
    const int T = kSome;
    constexpr int kVectors = kStreams + 1, kHalf = kEmbd / kCards;
    const size_t kRow = (size_t) kStreams * kEmbd;
    std::vector<uint16_t> rows((size_t) T * kEngramIn);
    std::normal_distribution<double> d(0, 0.4);
    for (uint16_t& r : rows) r = bf16_bits(d(rng));
    std::vector<int32_t> valid((size_t) T, 1);
    valid[4] = valid[128] = 0;
    const std::vector<float> bias = floats((size_t) kVectors * kEmbd, 0, 0.02, rng), row_norm = floats(kEngramIn, 1, 0.2, rng), gain = floats(kEmbd, 0.3, 0.1, rng),
                             gate = floats(kRow, 0, 1, rng), scale = floats(kRow, 0, 0.1, rng), post_norm = floats(kEmbd, 0.5, 0.2, rng);
    const auto* on_rows = dev(rows);
    const auto* on_valid = dev(valid);
    EngramWeights w;
    w.kv_bias = dev(bias), w.row_norm = dev(row_norm), w.gate = dev(gate), w.scale = dev(scale), w.gain = dev(gain);
    uint16_t* x = alloc<uint16_t>(std::max(T, g_bench ? kChunk : 0) * (size_t) kEngramIn);
    EngramKeys keys;
    std::vector<uint16_t> made[kCards];
    double worst = 0;
    bool alone = true;
    for (int card = 0; card < kCards; ++card) {
        Units m(kVectors * kHalf, kEngramIn, 0.03, rng);
        w.kv = m.on;
        uint16_t *own = alloc<uint16_t>((size_t) T * kVectors * kHalf), *one = alloc<uint16_t>((size_t) kVectors * kHalf);
        prompt_engram(w, card, on_rows, on_valid, T, x, own, nullptr);
        const auto& y = made[card] = host(own, (size_t) T * kVectors * kHalf);
        prompt_engram(w, card, on_rows + (size_t) kAlone * kEngramIn, on_valid + kAlone, 1, x, one, nullptr);
        alone = alone && same(y, (size_t) kAlone * kVectors * kHalf, host(one, (size_t) kVectors * kHalf), 0, (size_t) kVectors * kHalf);
        keys.halves[card] = own;
        for (int t : kLooked) {
            Values v(kEngramIn);
            for (int e = 0; e < kEngramRows; ++e) {
                double ss = 0;
                const uint16_t* const from = rows.data() + (size_t) t * kEngramIn + e * kEngramWidth;
                for (int c = 0; c < kEngramWidth; ++c) ss += std::pow(bf16_value(from[c]), 2);
                ss = valid[t] ? 1 / std::sqrt(ss / kEngramWidth + 0x1p-23) : 0;
                for (int c = 0; c < kEngramWidth; ++c) v[e * kEngramWidth + c] = bf16(bf16_value(from[c]) * ss * row_norm[e * kEngramWidth + c]);
            }
            for (int r = 0; r < m.rows; r += g_small ? 97 : 11) {
                Sum s;
                for (int k = 0; k < kEngramIn; ++k) s.add(m(r, k), v[k]);
                s.add(1, bias[(size_t) (r / kHalf) * kEmbd + card * kHalf + r % kHalf]);
                worst = larger(worst, beyond16(f32_from_f16(y[(size_t) t * kVectors * kHalf + r]), s.v) / s.size);
            }
        }
        if (card == 0 && g_bench) {
            uint16_t *many = alloc<uint16_t>((size_t) kChunk * kEngramIn), *to = alloc<uint16_t>((size_t) kChunk * kVectors * kHalf);
            const int32_t* ok = dev(std::vector<int32_t>((size_t) kChunk, 1));
            bench("engram T=2048", (double) m.bytes.size(), [&] { prompt_engram(w, card, many, ok, kChunk, x, to, nullptr); }, 40);
        }
    }
    within(worst, 2e-6, "engram keys");
    expect(alone, "engram keys: a row alone has the same bits");
    // the streams take them as a window does
    const std::vector<float> start = floats(T * kRow, 0, 1, rng), post = floats((size_t) T * kStreams, 1, 0.3, rng);
    float *h = dev(start), *h1 = alloc<float>(kRow), *posts = dev(post);
    const Launch own;
    const Output out(T, rng);
    std::vector<uint16_t> other((size_t) T * kEmbd);
    for (size_t i = 0; i < other.size(); ++i) other[i] = (uint16_t) (~out.words[i / 2] >> (16 * (i & 1)));
    Update u;
    u.own = dev(out.own), u.other = dev(other), u.norm = dev(post_norm);
    engram_add(w, h, posts, u, keys, on_valid, T, own.sums, own.arrived, g_abort, nullptr);
    const auto y = host(h, T * kRow);
    bool ok = true;
    for (int t : {0, 4, kStreamGroups, kAlone, T - 1}) {
        std::vector<uint16_t> kv((size_t) kVectors * kEmbd);
        for (int v = 0; v < kVectors; ++v)
            for (int c = 0; c < kEmbd; ++c) kv[(size_t) v * kEmbd + c] = made[c / kHalf][((size_t) t * kVectors + v) * kHalf + c % kHalf];
        must(cudaMemcpy(h1, start.data() + t * kRow, kRow * 4, cudaMemcpyHostToDevice));
        Update a = u;
        a.own = u.own + (size_t) t * kEmbd, a.other = nullptr, a.link = {nullptr, dev(words_of(other.data() + (size_t) t * kEmbd, kEmbd))};
        engram_add(w, h1, posts + (size_t) t * kStreams, a, {{nullptr, dev(words_of(kv.data(), kv.size()))}, {}}, on_valid + t, 1, own.sums, own.arrived, g_abort, nullptr);
        ok = ok && same(y, t * kRow, host(h1, kRow), 0, kRow);
    }
    expect(ok, "engram add: a window's bits");
    expect(all_zero(host(own.arrived, kStreamCounts)) && *g_abort == 0, "engram add: the counts are empty again");
    if (g_bench) {
        const size_t n = kChunk;
        EngramKeys k;
        for (auto& half : k.halves) half = alloc<uint16_t>(n * kVectors * kHalf);
        Update a = u;
        a.own = alloc<uint16_t>(n * kEmbd), a.other = alloc<uint16_t>(n * kEmbd);
        float *hh = alloc<float>(n * kRow), *pp = alloc<float>(n * kStreams);
        const int32_t* yes = dev(std::vector<int32_t>(n, 1));
        bench("engram add T=2048", (double) n * (2 * kRow * 4 + 4 * kEmbd + 2 * kVectors * kEmbd), [&] { engram_add(w, hh, pp, a, k, yes, kChunk, own.sums, own.arrived, g_abort, nullptr); }, 40);
    }
    release();
}

// ---- the experts ----

constexpr int kHalf = kExpertWidth / kCards;
struct Experts {   // work memory for T rows
    PromptExperts k;
    explicit Experts(int T) {
        const size_t n = (size_t) T, entries = n * kUsed;
        k.scores = alloc<float>(n * kExperts);
        for (Act8& half : k.input) half = blank(T, kHalf);
        k.shared = blank(T, kFfShare);
        k.plan = {alloc<uint16_t>(entries), alloc<float>(entries), alloc<int32_t>(2 * kExperts), alloc<int32_t>(kExperts), alloc<int32_t>(entries), alloc<int32_t>(1),
                  alloc<PromptPlan::Group>((size_t) prompt_groups(T))};
        k.hidden = blank((int) entries, kFfShare);
        k.parts = alloc<uint16_t>(entries * kExpertWidth), k.sum = alloc<float>(n * kHalf), k.give = alloc<uint16_t>(n * kHalf), k.got = alloc<uint16_t>(n * kHalf);
        k.wide = alloc<uint16_t>(n * kHalf), k.back = alloc<float>(n * kEmbd);
    }
};
struct PlanOnHost {
    int T;
    std::vector<uint16_t> pick;
    std::vector<float> share;
    std::vector<int32_t> entry;
    std::vector<PromptPlan::Group> group;
    std::vector<int> place;                      // of a row's pick among the entries
    PlanOnHost(const PromptPlan& p, int T) : T(T), pick(host(p.pick, (size_t) T * kUsed)), share(host(p.share, (size_t) T * kUsed)), entry(host(p.entry, (size_t) T * kUsed)),
                                             group(host(p.group, (size_t) host(p.groups, 1)[0])), place((size_t) T * kUsed, -1) {}
    void check(const std::string& name, const std::vector<float>& scores, const std::vector<float>& bias) {
        bool ok = true;
        double worst = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<int> order((size_t) kExperts);
            for (int e = 0; e < kExperts; ++e) order[e] = e;
            const auto p = [&](int e) { return sigmoid(scores[(size_t) t * kExperts + e]); };
            std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return p(i) + bias[i] > p(j) + bias[j]; });
            std::sort(order.begin(), order.begin() + kUsed);
            double sum = 0;
            for (int i = 0; i < kUsed; ++i) sum += p(order[i]);
            for (int i = 0; i < kUsed; ++i) {
                ok = ok && pick[(size_t) t * kUsed + i] == order[i];
                worst = larger(worst, std::fabs(share[(size_t) t * kUsed + i] - p(order[i]) / sum * kExpertScale));
            }
        }
        expect(ok, name + ": the likeliest, in order"), within(worst, 1e-5, name + ": weights");
        int at = 0, first = 0, before = -1, most = 0;
        for (int g = 0; g < (int) group.size(); ++g) {
            const auto& G = group[g];
            if (G.expert != before) first = g;
            const int many = G.kin >> 16;
            ok = ok && G.first == at && G.n >= 1 && G.n <= kGroupRows && G.expert >= before && (G.kin & 0xffff) == first && g < first + many &&
                 (g + 1 == first + many) == (g + 1 == (int) group.size() || group[g + 1].expert != G.expert) && (G.n == kGroupRows || g + 1 == first + many);
            for (int i = at; i < at + G.n && ok; ++i) {
                const int e = entry[i];
                ok = e >= 0 && e < T * kUsed && pick[e] == G.expert && place[e] < 0;
                if (ok) place[e] = i;
            }
            at += G.n, before = G.expert, most = std::max(most, many);
        }
        expect(ok && at == T * kUsed, name + ": every pick is an entry of its expert's groups, up to " + std::to_string(most) + " of them");
    }
};

void experts_section() {
    Rng rng(17);
    const int T = kSome, card = 1;
    Units router(kExperts, kEmbd, 0.02, rng), down(kHalf, kEmbd, 0.02, rng), up(kEmbd, kHalf, 0.02, rng);
    Matrix shared_in(iqt::Q8_0, 2 * kFfShare, kEmbd, rng), shared_out(iqt::Q8_0, kEmbd, kFfShare, rng);
    Rows x(T, kEmbd, rng), half(T, kHalf, rng, 128);           // the other card's, rounded as this one rounds its own
    ExpertWeights w;
    w.router = router.on, w.down = down.on, w.up = up.on, w.shared_in = shared_in.on, w.shared_out = shared_out.on;
    Experts all(T), one(1);
    prompt_experts_open(w, card, x.on_b, x.on, T, all.k, nullptr);
    prompt_experts_open(w, card, x.on_b + (size_t) kAlone * kEmbd, x.from(kAlone), 1, one.k, nullptr);
    const Fetched mine(all.k.input[card], T, kHalf), shared(all.k.shared, T, kFfShare);
    {
        const auto scores = host(all.k.scores, (size_t) T * kExperts);
        double es = 0, ei = 0, eh = 0;
        for (int t : kLooked) {
            for (int r = 0; r < kExperts; r += g_small ? 7 : 1) {
                Sum s;
                for (int c = 0; c < kEmbd; ++c) s.add(router(r, c), x.wide(t, c));
                es = larger(es, s.error(scores[(size_t) t * kExperts + r]));
            }
            for (int r = 0; r < kHalf; r += g_small ? 7 : 1) {
                Sum s;
                for (int c = 0; c < kEmbd; ++c) s.add(down(r, c), x.wide(t, c));
                ei = larger(ei, std::fabs(mine(t, r) - s.v) / mine.s[((size_t) t * kHalf + r) / kUnit]);
            }
            for (int r = 0; r < kFfShare; r += g_small ? 31 : 5) {
                const Values g = shared_in.row(r / 16 * 32 + r % 16), u = shared_in.row(r / 16 * 32 + 16 + r % 16);
                double a = 0, b = 0;
                for (int c = 0; c < kEmbd; ++c) a += g[c] * x.code(t, c), b += u[c] * x.code(t, c);
                eh = larger(eh, std::fabs(shared(t, r) - silu(a) * b) / std::max(shared.s[((size_t) t * kFfShare + r) / kUnit], 1e-30f));
            }
        }
        within(es, 2e-6, "experts open: scores"), within(ei, 0.501, "experts open: input, in steps"), within(eh, 0.501, "experts open: shared expert, in steps");
        expect(same(scores, (size_t) kAlone * kExperts, host(one.k.scores, kExperts), 0, kExperts) && mine.same_row(kAlone, Fetched(one.k.input[card], 1, kHalf), 0) &&
                   shared.same_row(kAlone, Fetched(one.k.shared, 1, kFfShare), 0),
               "experts open: a row alone has the same bits");
    }
    // the choice, from scores with ties; then of few experts, some of them every row's
    std::vector<float> scores = floats((size_t) T * kExperts, -2, 1.5, rng), bias = floats(kExperts, 0, 0.05, rng);
    for (int e = 0; e < kExperts; ++e) scores[(size_t) 2 * kExperts + e] = -1.0f - (float) (e % 40 != 7), bias[e] = 0;
    must(cudaMemcpy(all.k.scores, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice));
    prompt_experts_choose(dev(bias), T, all.k, nullptr);
    PlanOnHost(all.k.plan, T).check("experts choose", scores, bias);
    const std::vector<int> pool = {0, 3, 31, 32, 77, 100, 101, 102, 200, 255, 256, 300, 333, 400, 401, 480, 500, 510, 511};
    for (int e = 0; e < kExperts; ++e) {
        const auto at = std::find(pool.begin(), pool.end(), e) - pool.begin();
        bias[e] = at == (long) pool.size() ? -5.0f : at % 7 == 1 ? 3.0f : 0.02f * (float) (at % 3);
    }
    prompt_experts_choose(dev(bias), T, all.k, nullptr);
    PlanOnHost plan(all.k.plan, T);
    plan.check("experts choose, few of them", scores, bias);
    must(cudaMemcpy(one.k.scores, scores.data() + (size_t) kAlone * kExperts, kExperts * 4, cudaMemcpyHostToDevice));
    prompt_experts_choose(dev(bias), 1, one.k, nullptr);
    all.k.input[1 - card] = half.on, one.k.input[1 - card] = half.from(kAlone);
    const auto input = [&](int t, int c) { return c / kHalf == card ? mine(t, c % kHalf) : half.code(t, c % kHalf); };
    for (const int type : {iqt::Q1_0, iqt::IQ2_XXS, iqt::IQ2_XS, iqt::IQ2_S, iqt::IQ3_XXS}) {
        if (g_small && type != iqt::Q1_0 && type != iqt::IQ2_XS) continue;
        const std::string name = "experts " + std::to_string(type);
        const Pool in(type, 2 * kFfShare, kExpertWidth, pool, rng), out(type, kExpertWidth, kFfShare, pool, rng);
        prompt_experts(in.on, out.on, card, T, all.k, nullptr);
        prompt_experts(in.on, out.on, card, 1, one.k, nullptr);
        const Fetched hidden(all.k.hidden, T * kUsed, kFfShare);
        const auto parts = host(all.k.parts, (size_t) T * kUsed * kExpertWidth);
        const auto sum = host(all.k.sum, (size_t) T * kHalf), sum1 = host(one.k.sum, kHalf);
        const auto give = host(all.k.give, (size_t) T * kHalf), give1 = host(one.k.give, kHalf);
        double eh = 0, ep = 0, es = 0;
        for (int t : kLooked) {
            for (int p = 0; p < kUsed; p += g_small ? 7 : 2) {
                const size_t slot = (size_t) t * kUsed + p;
                const int e = (int) (std::find(pool.begin(), pool.end(), plan.pick[slot]) - pool.begin()), at = plan.place[slot];
                for (int r = 0; r < kFfShare; r += g_small ? 101 : 37) {
                    double a = 0, b = 0;
                    for (int c = 0; c < kExpertWidth; ++c) a += in.value(e, kExpertWidth, r / 16 * 32 + r % 16, c) * input(t, c), b += in.value(e, kExpertWidth, r / 16 * 32 + 16 + r % 16, c) * input(t, c);
                    eh = larger(eh, std::fabs(hidden(at, r) - std::min(silu(a), 10.0) * std::clamp(b, -10.0, 10.0)) / std::max(hidden.s[((size_t) at * kFfShare + r) / kUnit], 1e-30f));
                }
                for (int r = 0; r < kExpertWidth; r += g_small ? 211 : 41) {
                    Sum s;
                    for (int c = 0; c < kFfShare; ++c) s.add(out.value(e, kFfShare, r, c) * plan.share[slot], hidden(at, c));
                    ep = larger(ep, beyond16(f32_from_f16(parts[slot * kExpertWidth + r]), s.v) / s.size);
                }
            }
            for (int r = 0; r < kExpertWidth; ++r) {
                Sum s;
                for (int p = 0; p < kUsed; ++p) s.add(1, f32_from_f16(parts[((size_t) t * kUsed + p) * kExpertWidth + r]));
                const size_t at = (size_t) t * kHalf + r % kHalf;
                es = larger(es, r / kHalf == card ? s.error(sum[at]) : beyond16(f32_from_f16(give[at]), s.v) / std::max(s.size, 1e-30));
            }
        }
        within(eh, 0.501, name + " in, in steps"), within(ep, 2e-6, name + " out"), within(es, 1e-6, name + " sums");
        expect(same(sum, (size_t) kAlone * kHalf, sum1, 0, kHalf) && same(give, (size_t) kAlone * kHalf, give1, 0, kHalf), name + ": a row alone has the same bits");
        for (void* p : {(void*) in.on.w, (void*) out.on.w}) must(cudaFree(p)), g_memory.erase(std::find(g_memory.begin(), g_memory.end(), p));
    }
    // the way back, with the other card's part of the half
    const auto sum = host(all.k.sum, (size_t) T * kHalf);
    std::vector<uint16_t> got(sum.size());
    std::vector<double> whole(sum.size());
    std::normal_distribution<double> d(0, 0.02);
    for (size_t i = 0; i < got.size(); ++i) got[i] = f16_from_f32((float) d(rng)), whole[i] = bf16(sum[i] + f32_from_f16(got[i]));
    must(cudaMemcpy(all.k.got, got.data(), got.size() * 2, cudaMemcpyHostToDevice));
    must(cudaMemcpy(one.k.got, got.data() + (size_t) kAlone * kHalf, kHalf * 2, cudaMemcpyHostToDevice));
    uint16_t *own = alloc<uint16_t>((size_t) T * kEmbd), *alone = alloc<uint16_t>(kEmbd);
    prompt_experts_shared(w, T, all.k, nullptr), prompt_experts_close(w, T, all.k, own, nullptr);
    prompt_experts_shared(w, 1, one.k, nullptr), prompt_experts_close(w, 1, one.k, alone, nullptr);
    const int step = g_small ? 61 : 7;
    std::vector<Values> rows((size_t) kEmbd);
    for (int r = 0; r < kEmbd; r += step) rows[r] = shared_out.row(r);
    check_own("experts close", own, alone, [&](int t, int r) {
        Sum s;
        for (int c = 0; c < kHalf; ++c) s.add(up(r, c), whole[(size_t) t * kHalf + c]);
        for (int c = 0; c < kFfShare; ++c) s.add(rows[r][c], shared(t, c));
        return s;
    }, step);
    release();
    if (!g_bench) return;
    // a full run, its choice as skewed as scores of any rows make it: every expert has weights of its own
    const int n = kChunk;
    Rows many(n, kEmbd, rng);
    Experts k(n);
    w = {};
    Units router2(kExperts, kEmbd, 0.02, rng), down2(kHalf, kEmbd, 0.02, rng), up2(kEmbd, kHalf, 0.02, rng);
    Matrix in2(iqt::Q8_0, 2 * kFfShare, kEmbd, rng), out2(iqt::Q8_0, kEmbd, kFfShare, rng);
    w.router = router2.on, w.down = down2.on, w.up = up2.on, w.shared_in = in2.on, w.shared_out = out2.on;
    const float* on_bias = dev(std::vector<float>(kExperts, 0.0f));
    uint16_t* to = alloc<uint16_t>((size_t) n * kEmbd);
    bench("experts open T=2048", 0, [&] { prompt_experts_open(w, card, many.on_b, many.on, n, k.k, nullptr); }, 40);
    must(cudaMemcpy(k.k.scores, floats((size_t) n * kExperts, -2, 1.5, rng).data(), (size_t) n * kExperts * 4, cudaMemcpyHostToDevice));
    bench("experts choose T=2048", 0, [&] { prompt_experts_choose(on_bias, n, k.k, nullptr); }, 40);
    for (const int type : {iqt::Q1_0, iqt::IQ2_XXS, iqt::IQ2_XS, iqt::IQ2_S, iqt::IQ3_XXS}) {
        const Matrix one_in(type, 2 * kFfShare, kExpertWidth, rng), one_out(type, kExpertWidth, kFfShare, rng);
        uint8_t *a = alloc<uint8_t>(one_in.bytes.size() * kExperts), *b = alloc<uint8_t>(one_out.bytes.size() * kExperts);
        for (int e = 0; e < kExperts; ++e) {
            must(cudaMemcpy(a + one_in.bytes.size() * e, one_in.on.w, one_in.bytes.size(), cudaMemcpyDeviceToDevice));
            must(cudaMemcpy(b + one_out.bytes.size() * e, one_out.on.w, one_out.bytes.size(), cudaMemcpyDeviceToDevice));
        }
        bench("experts " + std::to_string(type) + " T=2048", (double) (one_in.bytes.size() + one_out.bytes.size()) * kExperts,
              [&] { prompt_experts({a, one_in.on.type}, {b, one_out.on.type}, card, n, k.k, nullptr); }, 20);
        for (void* p : {(void*) a, (void*) b}) must(cudaFree(p)), g_memory.erase(std::find(g_memory.begin(), g_memory.end(), p));
    }
    bench("experts shared T=2048", 0, [&] { prompt_experts_shared(w, n, k.k, nullptr); }, 40);
    bench("experts close T=2048", 0, [&] { prompt_experts_close(w, n, k.k, to, nullptr); }, 40);
    release();
}

}  // namespace

int main(int argc, char** argv) {
    return run_sections(argc, argv, {{"open", open_section}, {"out", out_section}, {"window", window_section}, {"sparse", sparse_section}, {"dense", dense_section}, {"streams", streams_section}, {"engram", engram_section},
                                     {"experts", experts_section}});
}
