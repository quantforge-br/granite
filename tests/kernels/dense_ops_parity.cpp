// tests/kernels/dense_ops_parity.cpp - the dense stack's element-wise kernels (granite/kernels/dense_ops.hpp) and the block
// drafters' windowed attention (gqa_window_attn) against CPU references in double precision, at the Qwen3.8-27B widths
// (5120 hidden, 17408 FFN) and its DFlash 2 drafter's (32 x 128 query heads, 8 KV heads, a 2048-cell window, groups of
// 16 channels, 16 candidates of rank 256), and Inkling 2's DSpark window (24 x 128 query heads, 8 KV heads, a block's
// shared 1,024-position window).  Prints max abs / rel error per kernel and a microbench line for dyn_conv4.  Exit 77
// without a GPU.
#include "granite/kernels/dense_ops.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/kernels/gqa_attn.hpp"
#include "granite/kernels/logprobs.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

std::mt19937 rng(11);
std::normal_distribution<float> nd(0.f, 1.f);
cudaStream_t S;
int fails = 0;

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaStreamSynchronize(S);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
std::vector<float> randn(size_t n, float sd = 1.f) {
    std::vector<float> v(n);
    for (auto& x : v) x = sd * nd(rng);
    return v;
}
void report(const char* what, const std::vector<float>& got, const std::vector<double>& want, double tol) {
    double a = 0, r = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = std::fabs(got[i] - want[i]);
        a = std::max(a, e);
        r = std::max(r, e / std::max(std::fabs(want[i]), 1e-3));
    }
    std::printf("%-22s max abs %.3g rel %.3g%s\n", what, a, r, a > tol ? "  FAIL" : "");
    if (a > tol) ++fails;
}
uint16_t bf(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float fb(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    cudaStreamCreate(&S);
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    const int H = 5120, FF = 17408, T = 8;
    {   // rms_norm_rows into a strided output
        auto x = randn((size_t) T * H), w = randn(H, 0.2f);
        for (auto& v : w) v += 1.0f;
        float *dx = up(x), *dw = up(w), *dy = nullptr;
        cudaMalloc(&dy, (size_t) T * 2 * H * 4);
        granite::kernels::rms_norm_rows(dx, dw, dy, T, H, 1e-6f, S, 2 * H);
        auto y = down(dy, (size_t) T * 2 * H);
        std::vector<float> got;
        std::vector<double> want;
        for (int t = 0; t < T; ++t) {
            double ss = 0;
            for (int c = 0; c < H; ++c) ss += (double) x[(size_t) t * H + c] * x[(size_t) t * H + c];
            const double inv = 1.0 / std::sqrt(ss / H + 1e-6);
            for (int c = 0; c < H; ++c) {
                got.push_back(y[(size_t) t * 2 * H + c]);
                want.push_back(x[(size_t) t * H + c] * inv * w[c]);
            }
        }
        report("rms_norm_rows", got, want, 1e-4);
    }
    {   // swiglu_scaled with NVFP4 tensor scales
        auto g = randn((size_t) T * FF, 3.f), u = randn((size_t) T * FF, 3.f);
        std::vector<float> sg = {0.37f}, su = {1.9f};
        float *dg = up(g), *du = up(u), *dsg = up(sg), *dsu = up(su), *dh = nullptr;
        cudaMalloc(&dh, (size_t) T * FF * 4);
        granite::kernels::swiglu_scaled(dg, du, dsg, dsu, dh, T, FF, FF, S);
        auto h = down(dh, (size_t) T * FF);
        std::vector<double> want(h.size());
        for (size_t i = 0; i < h.size(); ++i) {
            const double a = (double) g[i] * sg[0], b = (double) u[i] * su[0];
            want[i] = a / (1 + std::exp(-a)) * b;
        }
        report("swiglu_scaled", h, want, 1e-4);
    }
    {   // bf16_rows_dot (the GDN gates' and the selector's projections)
        const int N = 96;
        auto x = randn((size_t) T * H);
        std::vector<uint16_t> w((size_t) N * H);
        for (auto& v : w) v = bf(0.02f * nd(rng));
        float* dx = up(x);
        uint16_t* dw = up(w);
        float* dy = nullptr;
        cudaMalloc(&dy, (size_t) T * N * 4);
        granite::kernels::bf16_rows_dot(dx, dw, dy, T, N, H, S);
        auto y = down(dy, (size_t) T * N);
        std::vector<double> want(y.size());
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < N; ++n) {
                double a = 0;
                for (int k = 0; k < H; ++k) a += (double) x[(size_t) t * H + k] * fb(w[(size_t) n * H + k]);
                want[(size_t) t * N + n] = a;
            }
        report("bf16_rows_dot", y, want, 3e-4);   // tf32 tensor cores: two-term x, but the mma accumulates below fp32
    }
    if (cc_major < 9) std::printf("gdn_gating_proj: skipped (thread-block clusters need compute capability 9.0)\n");
    else {   // gdn_gating_proj against a double reference, a 2,048-row chunk and a ragged one
        const int HV = 48, N = 2 * HV;
        std::vector<uint16_t> w((size_t) N * H);
        for (auto& v : w) v = bf(0.02f * nd(rng));
        auto dt = randn(HV, 0.5f), sa = randn(HV, 0.3f);
        for (auto& v : sa) v = -std::exp(v);
        uint16_t* dw = up(w);
        float *ddt = up(dt), *dsa = up(sa);
        for (const int Tc : {2048, 37}) {
            auto x = randn((size_t) Tc * H);
            for (size_t i = 0; i < x.size(); i += 97) x[i] *= 8.f;   // a few large activations
            float *dx = up(x), *dg = nullptr, *db = nullptr;
            cudaMalloc(&dg, (size_t) Tc * HV * 4);
            cudaMalloc(&db, (size_t) Tc * HV * 4);
            granite::kernels::gdn_gating_proj(dx, dw, ddt, dsa, dg, db, Tc, HV, H, S);
            auto g = down(dg, (size_t) Tc * HV), b = down(db, (size_t) Tc * HV);
            std::vector<float> gg, bb;
            std::vector<double> wg, wb;
            for (int t = 0; t < Tc; t += (Tc > 100 ? 7 : 1))
                for (int h = 0; h < HV; ++h) {
                    double a = 0, bs = 0;
                    for (int k = 0; k < H; ++k) {
                        a += (double) x[(size_t) t * H + k] * fb(w[(size_t) h * H + k]);
                        bs += (double) x[(size_t) t * H + k] * fb(w[(size_t) (HV + h) * H + k]);
                    }
                    const double v = a + dt[h];
                    wg.push_back((v > 20 ? v : std::log1p(std::exp(v))) * sa[h]);
                    wb.push_back(1.0 / (1.0 + std::exp(-bs)));
                    gg.push_back(g[(size_t) t * HV + h]); bb.push_back(b[(size_t) t * HV + h]);
                }
            std::printf("T = %d:\n", Tc);
            report("  gdn_gating_proj g", gg, wg, 3e-4);
            report("  gdn_gating_proj beta", bb, wb, 3e-5);
        }
    }
    {   // dyn_conv2: base + dynamic two-tap convolution along the block, 16-channel groups
        const int G = 16, groups = H / G, LD = 4 * groups;
        auto x = randn((size_t) T * H), dyn = randn((size_t) T * LD, 0.3f), base = randn(2 * (size_t) H, 0.5f);
        float *dx = up(x), *dd = up(dyn), *db = up(base), *dy = nullptr;
        cudaMalloc(&dy, (size_t) T * H * 4);
        granite::kernels::dyn_conv2(dx, dd + 2 * groups, LD, db, dy, T, H, G, S);   // the second half, as `finish` reads
        auto y = down(dy, (size_t) T * H);
        std::vector<double> want(y.size());
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < H; ++c) {
                const float* dr = &dyn[(size_t) t * LD + 2 * groups];
                double a = ((double) base[c] + dr[c / G]) * x[(size_t) t * H + c];
                if (t > 0) a += ((double) base[H + c] + dr[groups + c / G]) * x[(size_t) (t - 1) * H + c];
                want[(size_t) t * H + c] = a;
            }
        report("dyn_conv2", y, want, 1e-5);
        // dyn_conv2_add: bitwise dyn_conv2, then the add
        auto r0 = randn((size_t) T * H);
        float* dr = up(r0);
        granite::kernels::dyn_conv2_add(dx, dd + 2 * groups, LD, db, dr, T, H, G, S);
        auto ra = down(dr, (size_t) T * H);
        int add_differ = 0;
        for (size_t i = 0; i < ra.size(); ++i) {
            const float w = r0[i] + y[i];
            if (std::memcmp(&ra[i], &w, 4) != 0) ++add_differ;
        }
        std::printf("dyn_conv2_add           values differing from dyn_conv2 then the add: %d of %zu\n", add_differ, ra.size());
        if (add_differ) ++fails;
    }
    {   // dyn_conv4: the same convolution over four taps, a block of 16 rows
        const int G = 16, groups = H / G, LD = 8 * groups, B = 16;
        auto x = randn((size_t) B * H), dyn = randn((size_t) B * LD, 0.3f), base = randn(8 * (size_t) H, 0.5f);
        float *dx = up(x), *dd = up(dyn), *db = up(base), *dy = nullptr;
        cudaMalloc(&dy, (size_t) B * H * 4);
        granite::kernels::dyn_conv4(dx, dd + 4 * groups, LD, db + 4 * H, dy, B, H, G, S);   // the second side
        auto y = down(dy, (size_t) B * H);
        std::vector<double> want(y.size());
        for (int t = 0; t < B; ++t)
            for (int c = 0; c < H; ++c) {
                const float* dr = &dyn[(size_t) t * LD + 4 * groups];
                double a = 0;
                for (int o = 0; o < 4 && o <= t; ++o)
                    a += ((double) base[(size_t) (4 + o) * H + c] + dr[o * groups + c / G]) * x[(size_t) (t - o) * H + c];
                want[(size_t) t * H + c] = a;
            }
        report("dyn_conv4", y, want, 1e-5);
        // a row's values do not depend on the rows after it
        granite::kernels::dyn_conv4(dx, dd + 4 * groups, LD, db + 4 * H, dy, 5, H, G, S);
        auto y5 = down(dy, (size_t) 5 * H);
        const int rows_differ = std::memcmp(y5.data(), y.data(), y5.size() * 4) != 0;
        std::printf("dyn_conv4               a shorter block's rows differ: %d\n", rows_differ);
        if (rows_differ) ++fails;
        auto r0 = randn((size_t) B * H);
        float* dr = up(r0);
        granite::kernels::dyn_conv4_add(dx, dd + 4 * groups, LD, db + 4 * H, dr, B, H, G, S);
        auto ra = down(dr, (size_t) B * H);
        int add_differ = 0;
        for (size_t i = 0; i < ra.size(); ++i) {
            const float w = r0[i] + y[i];
            if (std::memcmp(&ra[i], &w, 4) != 0) ++add_differ;
        }
        std::printf("dyn_conv4_add           values differing from dyn_conv4 then the add: %d of %zu\n", add_differ, ra.size());
        if (add_differ) ++fails;
        cudaStreamSynchronize((cudaStream_t) S);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 1000; ++i) granite::kernels::dyn_conv4(dx, dd + 4 * groups, LD, db + 4 * H, dy, B, H, G, S);
        cudaStreamSynchronize((cudaStream_t) S);
        std::printf("bench: dyn_conv4 %d rows x %d channels: %.1f us\n", B, H,
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 1000);
    }
    {   // candidate_path against the same walk on the CPU
        const int V = 4096, R = 256, K = 16, P = 7;
        std::vector<uint16_t> pred((size_t) V * R), succ((size_t) V * R);
        for (auto& v : pred) v = bf(0.3f * nd(rng));
        for (auto& v : succ) v = bf(0.3f * nd(rng));
        auto h = randn((size_t) P * R, 0.3f);
        std::vector<float> lp((size_t) P * granite::kernels::kLogprobStride, 0.f);
        for (int p = 0; p < P; ++p)
            for (int k = 0; k < K; ++k) {
                int32_t id = (int32_t) (rng() % V);
                std::memcpy(&lp[(size_t) p * granite::kernels::kLogprobStride + 2 + 2 * k], &id, 4);
                lp[(size_t) p * granite::kernels::kLogprobStride + 3 + 2 * k] = -0.3f * k + 0.1f * nd(rng);
            }
        const int32_t anchor = 17;
        float *dlp = up(lp), *dh = up(h), *dconf = nullptr;
        uint16_t *dp = up(pred), *ds = up(succ);
        int32_t *da = up(std::vector<int32_t>{anchor}), *dids = nullptr;
        cudaMalloc(&dids, P * 4);
        cudaMalloc(&dconf, P * 4);
        granite::kernels::candidate_path(dlp, granite::kernels::kLogprobStride, K, dh, dp, ds, R, da, P, dids, dconf, {}, S);
        auto ids = down(dids, P);
        auto conf = down(dconf, P);
        int32_t prev = anchor;
        int differ = 0;
        std::vector<float> gc;
        std::vector<double> wc;
        for (int p = 0; p < P; ++p) {
            double best = -1e300, z = 0;
            int bk = 0;
            std::vector<double> sc(K);
            for (int k = 0; k < K; ++k) {
                int32_t c;
                std::memcpy(&c, &lp[(size_t) p * granite::kernels::kLogprobStride + 2 + 2 * k], 4);
                double d = 0;
                for (int r = 0; r < R; ++r) d += (double) fb(pred[(size_t) prev * R + r]) * h[(size_t) p * R + r] * fb(succ[(size_t) c * R + r]);
                sc[(size_t) k] = lp[(size_t) p * granite::kernels::kLogprobStride + 3 + 2 * k] + d;
                if (sc[(size_t) k] > best) { best = sc[(size_t) k]; bk = k; }
            }
            for (double v : sc) z += std::exp(v - best);
            std::memcpy(&prev, &lp[(size_t) p * granite::kernels::kLogprobStride + 2 + 2 * bk], 4);
            differ += prev != ids[(size_t) p];
            prev = ids[(size_t) p];   // follow the GPU's path so one tie does not cascade
            gc.push_back(conf[(size_t) p]);
            wc.push_back(1.0 / z);
        }
        std::printf("candidate_path          picks differing from the CPU walk: %d of %d\n", differ, P);
        if (differ) ++fails;
        report("candidate_path conf", gc, wc, 1e-4);
    }
    {   // candidate_tree against the same growth on the CPU
        namespace gk = granite::kernels;
        const int V = 4096, R = 256, K = 16, P = 15;
        std::vector<uint16_t> pred((size_t) V * R), succ((size_t) V * R);
        for (auto& v : pred) v = bf(0.3f * nd(rng));
        for (auto& v : succ) v = bf(0.3f * nd(rng));
        auto h = randn((size_t) P * R, 0.3f);
        std::vector<float> lp((size_t) P * gk::kLogprobStride, 0.f);
        for (int p = 0; p < P; ++p)
            for (int k = 0; k < K; ++k) {
                int32_t id = (int32_t) (rng() % V);
                std::memcpy(&lp[(size_t) p * gk::kLogprobStride + 2 + 2 * k], &id, 4);
                lp[(size_t) p * gk::kLogprobStride + 3 + 2 * k] = -0.3f * k + 0.1f * nd(rng);
            }
        const int32_t anchor = 23;
        float *dlp = up(lp), *dh = up(h);
        uint16_t *dp = up(pred), *ds = up(succ);
        int32_t* da = up(std::vector<int32_t>{anchor});
        gk::DraftTree* dtree = nullptr;
        cudaMalloc(&dtree, sizeof(gk::DraftTree));
        for (const float scale : {1.0f, 0.6f})
            for (const int NN : {16, 32, 3}) {
                gk::candidate_tree(dlp, gk::kLogprobStride, K, dh, dp, ds, R, da, P, NN, scale, dtree, S);
                gk::DraftTree got;
                cudaStreamSynchronize(S);
                cudaMemcpy(&got, dtree, sizeof got, cudaMemcpyDeviceToHost);
                struct Open {
                    double score, chance;
                    int32_t tok;
                    int node;
                };
                std::vector<Open> open;
                std::vector<double> score{0.0}, chance{1.0};
                std::vector<int32_t> tok{anchor}, par{-1}, dep{0};
                for (int node = 0; node + 1 < NN; ++node) {
                    if (dep[(size_t) node] < P) {
                        const int p = dep[(size_t) node];
                        std::vector<double> sc(K);
                        std::vector<int32_t> cd(K);
                        double best = -1e300, z = 0, zs = 0;
                        for (int k = 0; k < K; ++k) {
                            std::memcpy(&cd[(size_t) k], &lp[(size_t) p * gk::kLogprobStride + 2 + 2 * k], 4);
                            double d = 0;
                            for (int r = 0; r < R; ++r)
                                d += (double) fb(pred[(size_t) tok[(size_t) node] * R + r]) * h[(size_t) p * R + r] * fb(succ[(size_t) cd[(size_t) k] * R + r]);
                            sc[(size_t) k] = lp[(size_t) p * gk::kLogprobStride + 3 + 2 * k] + d;
                            best = std::max(best, sc[(size_t) k]);
                        }
                        for (double v : sc) {
                            z += std::exp(v - best);
                            zs += std::exp((v - best) * scale);
                        }
                        for (int k = 0; k < K; ++k)
                            open.push_back({score[(size_t) node] + (sc[(size_t) k] - best) * scale - std::log(zs), std::exp(sc[(size_t) k] - best) / z,
                                            cd[(size_t) k], node});
                    }
                    size_t at = 0;
                    for (size_t i = 1; i < open.size(); ++i)
                        if (open[i].score > open[at].score) at = i;
                    const Open o = open[at];
                    open[at].score = -1e300;
                    score.push_back(o.score);
                    chance.push_back(o.chance);
                    tok.push_back(o.tok);
                    par.push_back(o.node);
                    dep.push_back(dep[(size_t) o.node] + 1);
                }
                int differ = got.n_nodes != NN;
                std::vector<float> gc;
                std::vector<double> wc;
                for (int i = 0; i < NN && !differ; ++i) {
                    differ += got.tokens[i] != tok[(size_t) i] || got.parent[i] != par[(size_t) i] || got.depth[i] != dep[(size_t) i];
                    gc.push_back(got.chance[i]);
                    wc.push_back(chance[(size_t) i]);
                }
                std::printf("candidate_tree          %2d nodes, scale %.1f: nodes differing from the CPU's: %d\n", NN, (double) scale, differ);
                if (differ) ++fails;
                else report("candidate_tree chance", gc, wc, 1e-4);
            }
        // more nodes than the rows have candidates for: the tree ends where nothing is open
        gk::candidate_tree(dlp, gk::kLogprobStride, 1, dh, dp, ds, R, da, 2, 8, 1.0f, dtree, S);
        gk::DraftTree got;
        cudaStreamSynchronize(S);
        cudaMemcpy(&got, dtree, sizeof got, cudaMemcpyDeviceToHost);
        const bool short_ok = got.n_nodes == 3 && got.parent[1] == 0 && got.parent[2] == 1 && got.depth[2] == 2;
        std::printf("candidate_tree          a tree of two rows of one candidate holds %d nodes%s\n", got.n_nodes, short_ok ? "" : "  FAIL");
        if (!short_ok) ++fails;
    }
    // gqa_window_attn: the DFlash 2 drafter's shape (8 non-causal rows over a 2048-cell window, each row its own), then
    // Inkling 2's DSpark (24 query heads, every row of the block in the anchor's 1,024-position window); both caches wrap
    struct WinCase {
        const char* name;
        int NH, W, CAP;
        int64_t pos;
        bool block;
    };
    for (const WinCase& wc : {WinCase{"gqa_window_attn", 32, 2048, 2048 + 256, 5000, false},
                              WinCase{"gqa_window_attn block", 24, 1025, 1088, 3000, true}}) {
        const int NH = wc.NH, NKV = 8, HD = 128, W = wc.W, CAP = wc.CAP, B = 8;
        const int64_t pos = wc.pos;
        std::vector<uint16_t> kc((size_t) CAP * NKV * HD), vc(kc.size());
        for (auto& v : kc) v = granite::kernels::f16_from_f32(nd(rng));
        for (auto& v : vc) v = granite::kernels::f16_from_f32(nd(rng));
        auto q = randn((size_t) B * NH * HD);
        float* dq = up(q);
        uint16_t *dk = up(kc), *dv = up(vc);
        float *dout = nullptr, *dscr = nullptr;
        cudaMalloc(&dout, (size_t) B * NH * HD * 4);
        cudaMalloc(&dscr, granite::kernels::gqa_decode_scratch_floats(CAP, B, NH, HD) * 4);
        granite::kernels::gqa_window_attn(dq, dk, dv, NH, NKV, HD, pos, B, pos + B, W, CAP, dscr, CAP, dout, S, wc.block);
        auto out = down(dout, (size_t) B * NH * HD);
        std::vector<double> want(out.size());
        for (int t = 0; t < B; ++t)
            for (int h = 0; h < NH; ++h) {
                const int kvh = h / (NH / NKV);
                const int64_t lo = pos + (wc.block ? 0 : t) - W + 1, hi = pos + B;
                std::vector<double> s;
                double mx = -1e300;
                for (int64_t p = lo; p < hi; ++p) {
                    double d = 0;
                    for (int i = 0; i < HD; ++i)
                        d += (double) q[((size_t) t * NH + h) * HD + i] * granite::kernels::f32_from_f16(kc[(((size_t) (p % CAP)) * NKV + kvh) * HD + i]);
                    s.push_back(d / std::sqrt((double) HD));
                    mx = std::max(mx, s.back());
                }
                double l = 0;
                for (auto& v : s) { v = std::exp(v - mx); l += v; }
                for (int i = 0; i < HD; ++i) {
                    double a = 0;
                    for (size_t j = 0; j < s.size(); ++j)
                        a += s[j] * granite::kernels::f32_from_f16(vc[(((size_t) ((lo + (int64_t) j) % CAP)) * NKV + kvh) * HD + i]);
                    want[((size_t) t * NH + h) * HD + i] = a / l;
                }
            }
        report(wc.name, out, want, 2e-4);
        cudaFree(dq);
        cudaFree(dk);
        cudaFree(dv);
        cudaFree(dout);
        cudaFree(dscr);
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
