// src/models/muse_glimmer/vision.cpp - Muse Glimmer image input: the release's preprocessing (its image processor) and
// the image encoder on the card, its products on cuBLAS (BF16 in, fp32 accumulation), its residual in fp32, its layers
// streamed from page-locked RAM.
#include "models/muse_glimmer/vision.hpp"

#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/models/muse_glimmer/vision_kernels.hpp"
#include "granite/vision/mmproj.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <utility>

namespace granite::models::muse_glimmer {

namespace {

namespace bk = granite::kernels;
using vision::TensorRef;

constexpr int kCell = 2 * kPatch;                   // pixels a row's 2x2 block of patches spans
constexpr int kPatchValues = 2 * 3 * kPatch * kPatch;   // a patch row: both temporal slices
constexpr float kLayerEps = 1e-5f;                  // the release's layers' LayerNorm (the file's eps is the outer norms')
constexpr uint64_t kAttentionBytes = 256ull << 20;  // the scores and probabilities a pass of query rows may take
constexpr uint64_t kCublasWorkspace = 32ull << 20;

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

bool blas_ok(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string(what) + ": cuBLAS status " + std::to_string((int) s);
    return false;
}

std::string shape_text(const std::vector<int64_t>& ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i) s += (i ? "," : "") + std::to_string(ne[i]);
    return s + "]";
}

// The tensor `name` of exactly the shape `ne` (ggml order); null with `err` otherwise.
const TensorRef* shaped(const vision::Mmproj& mp, const std::string& name, std::initializer_list<int64_t> ne, std::string& err) {
    const TensorRef* t = mp.find(name);
    if (!t) {
        err = "the projector has no " + name;
        return nullptr;
    }
    if (t->ne != std::vector<int64_t>(ne)) {
        err = name + " is " + shape_text(t->ne) + ", the encoder reads " + shape_text(std::vector<int64_t>(ne));
        return nullptr;
    }
    return t;
}

// A matrix the encoder widens to BF16: F32, F16, BF16, or Q4_1 / Q8_0 in whole blocks of a row.
bool readable(const TensorRef* t, std::string& err) {
    const int type = (int) t->type;
    const bool blocks = type == kGgmlQ4_1 || type == kGgmlQ8_0;
    if (v_type_bytes(type, t->elems()) < 0 || (blocks && t->ne[0] % 32)) {
        err = t->name + ": ggml type " + std::to_string(type) + ", the encoder reads F32, F16, BF16, Q4_1 or Q8_0";
        return false;
    }
    if ((uint64_t) v_type_bytes(type, t->elems()) != t->bytes) {
        err = t->name + ": its bytes do not match its shape";
        return false;
    }
    return true;
}

// A vector the encoder reads in fp32: F32, F16 or BF16.
bool to_f32(const TensorRef* t, float* out, std::string& err) {
    const int64_t n = t->elems();
    if (t->type == (uint32_t) kGgmlF32) {
        std::memcpy(out, t->data, (size_t) n * 4);
    } else if (t->type == (uint32_t) kGgmlF16 || t->type == (uint32_t) kGgmlBf16) {
        const uint16_t* s = static_cast<const uint16_t*>(t->data);
        for (int64_t i = 0; i < n; ++i) out[i] = t->type == (uint32_t) kGgmlF16 ? bk::f32_from_f16(s[i]) : bk::f32_from_bf16(s[i]);
    } else {
        err = t->name + ": ggml type " + std::to_string(t->type) + ", the encoder reads F32, F16 or BF16 there";
        return false;
    }
    return true;
}

}  // namespace

// ---- preprocessing

namespace {

// CPython's hash of a tuple of two small non-negative ints (xxHash-based, 64-bit).
uint64_t tuple_hash(uint64_t a, uint64_t b) {
    constexpr uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull, P5 = 2870177450012600261ull;
    uint64_t acc = P5;
    for (const uint64_t x : {a, b}) {
        acc += x * P2;
        acc = (acc << 31) | (acc >> 33);
        acc *= P1;
    }
    acc += 2 ^ (P5 ^ 3527539ull);
    return acc == ~0ull ? 1546275796ull : acc;
}

}  // namespace

ImagePlan plan_image(int w, int h, int max_tokens) {
    // transformers' smart_resize: the floor and ceiling of the ideal cell counts, the pair closest to the picture's aspect
    // ratio within the cap. Between pairs as close, the first in the order Python's set of them iterates: its eight slots,
    // filled in product order by CPython's probing.
    double ih = (double) h / kCell, iw = (double) w / kCell;
    const double ratio = ih > 0 ? iw / ih : 1.0;
    if (ih * iw > max_tokens) {
        ih = std::pow(max_tokens / ratio, 0.5);
        iw = ih * ratio;
    }
    const int64_t hs[2] = {(int64_t) std::floor(ih), (int64_t) std::ceil(ih)}, ws[2] = {(int64_t) std::floor(iw), (int64_t) std::ceil(iw)};
    int64_t slot[8][2];
    bool used[8] = {};
    for (const int64_t a : hs)
        for (const int64_t b : ws) {
            const uint64_t hash = tuple_hash((uint64_t) a, (uint64_t) b);
            uint64_t i = hash & 7, perturb = hash;
            while (used[i] && (slot[i][0] != a || slot[i][1] != b)) {
                perturb >>= 5;
                i = (i * 5 + 1 + perturb) & 7;
            }
            used[i] = true;
            slot[i][0] = a;
            slot[i][1] = b;
        }
    const double target = (double) h / (double) w;
    int64_t bh = -1, bw = -1;
    double best = 0;
    for (int i = 0; i < 8; ++i) {
        if (!used[i]) continue;
        const int64_t a = slot[i][0], b = slot[i][1];
        if (a < 1 || b < 1 || a * b > max_tokens) continue;
        const double d = std::fabs((double) a / (double) b - target);
        if (bh < 0 || d < best) {
            bh = a;
            bw = b;
            best = d;
        }
    }
    if (bh < 0) {   // Python's round: half to even
        bh = std::max<int64_t>(1, (int64_t) std::nearbyint(ih));
        bw = std::max<int64_t>(1, (int64_t) std::nearbyint(iw));
    }
    return {(int) (2 * bw), (int) (2 * bh)};
}

void over_white(vision::Image& img, const std::vector<uint8_t>& alpha) {
    // Pillow's AlphaComposite.c over an opaque white picture, 7 bits of extra precision
    for (size_t i = 0; i < alpha.size(); ++i) {
        const uint32_t a = alpha[i];
        for (int c = 0; c < 3; ++c) {
            uint8_t& v = img.rgb[i * 3 + c];
            if (a == 0) {
                v = 255;
                continue;
            }
            const uint32_t coef1 = a * 255 * 255 * 128 / (a * 255 + 255 * (255 - a)), coef2 = 255 * 128 - coef1;
            const uint32_t t = v * coef1 + 255 * coef2 + (0x80 << 7);
            v = (uint8_t) (((((t >> 8) + t) >> 8)) >> 7);
        }
    }
}

void preprocess(const vision::Image& src, const ImagePlan& p, const float mean[3], const float std[3], std::vector<float>& planar) {
    const vision::Image img = vision::resize_lanczos_to(src, p.w(), p.h());
    const size_t plane = (size_t) p.w() * p.h();
    planar.resize(plane * 3);
    for (int c = 0; c < 3; ++c) {
        // the processor's rescale folded into its mean and std, in fp32
        const float m = mean[c] * 255.0f, s = std[c] * 255.0f;
        for (size_t i = 0; i < plane; ++i) planar[(size_t) c * plane + i] = ((float) img.rgb[i * 3 + c] - m) / s;
    }
}

void window_order(int gx, int gy, int win, std::vector<int32_t>& order, std::vector<int>& spans) {
    order.clear();
    spans.clear();
    for (int wy = 0; wy < gy; wy += win)
        for (int wx = 0; wx < gx; wx += win) {
            const int ey = std::min(gy, wy + win), ex = std::min(gx, wx + win);
            for (int y = wy; y < ey; ++y)
                for (int x = wx; x < ex; ++x) order.push_back(y * gx + x);
            spans.push_back((ey - wy) * (ex - wx));
        }
}

// ---- the encoder

namespace {

// A layer's matrix as the file stores it, at `at` of the layer's bytes.
struct Mat {
    uint64_t at = 0;
    int type = 0;
    int64_t elems = 0;
};

// A layer in page-locked RAM: its matrices (q, k, v, out, up, down) and its fp32 vectors (`small`: ln1 w, b, ln2 w, b,
// the q, k, v biases, out's, up's and down's), at `at` of the staging.
struct Layer {
    uint64_t at = 0, bytes = 0, small = 0;
    Mat mat[6];
};

}  // namespace

struct ImageEncoder::Impl {
    int W = 0, F = 0, H = 0, hd = 0, L = 0, E = 0, P = 0, side = 0, device = 0;
    float eps = 1e-5f, text_eps = 1e-5f, mean[3] = {}, std[3] = {};
    std::string dump;
    // the global tensors' offsets in the staging (and on the card): the patch embedding BF16 [W][kPatchValues], the
    // position table fp32 [side * side][W], ln_pre's and ln_post's w and b fp32, the rotation's inverse frequencies fp32
    // [hd / 4], the adapter's and the projection's matrices BF16
    uint64_t g_patch = 0, g_pos = 0, g_ln = 0, g_inv = 0, g_mm[3] = {}, g_bytes = 0;
    std::vector<Layer> layers;
    uint64_t raw_bytes = 0;   // the largest layer's bytes
    uint64_t lay_bytes = 0;   // a layer's matrices in BF16: qkv [3W][W], out [W][W], up [F][W], down [W][F]
    uint8_t* host = nullptr;  // page-locked: the globals, then every layer
    uint64_t host_bytes = 0;
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ready[2] = {}, freed[2] = {};
    cublasHandle_t blas = nullptr;
    uint8_t* base = nullptr;   // the work buffers, while an encode holds them
    uint64_t held = 0;
    bool loaded = false;       // the globals are in the held buffers

    ~Impl() {
        if (device >= 0) cudaSetDevice(device);
        if (s) cudaStreamSynchronize(s);
        if (cs) cudaStreamSynchronize(cs);
        if (base) cudaFree(base);
        if (blas) cublasDestroy(blas);
        for (int i = 0; i < 2; ++i) {
            if (ready[i]) cudaEventDestroy(ready[i]);
            if (freed[i]) cudaEventDestroy(freed[i]);
        }
        if (s) cudaStreamDestroy(s);
        if (cs) cudaStreamDestroy(cs);
        if (host) cudaFreeHost(host);
    }
    static int max_patches() { return 4 * kMaxImageTokens; }
    // The work buffers of n patches: the parts every picture needs first, so the globals stay where they were loaded.
    struct Region {
        uint8_t *globals, *raw[2], *lay;
        void* ws;
        float* x;
        uint16_t *h, *q, *k, *v;
        int32_t *order, *inv, *pos;
        uint8_t* big;
        uint64_t big_bytes, bytes;
    };
    Region carve(uint8_t* at, int n) const {
        Region r{};
        uint64_t o = 0;
        auto take = [&](uint64_t b) {
            uint8_t* p = at ? at + o : nullptr;
            o += align(b);
            return p;
        };
        r.globals = take(g_bytes);
        r.raw[0] = take(raw_bytes);
        r.raw[1] = take(raw_bytes);
        r.lay = take(lay_bytes);
        r.ws = take(kCublasWorkspace);
        const uint64_t N = (uint64_t) n, nm = N / 4, wide = std::max(N * W, nm * P);
        r.x = (float*) take(N * W * 4);
        r.h = (uint16_t*) take(N * W * 2);
        r.q = (uint16_t*) take(wide * 2);
        r.k = (uint16_t*) take(wide * 2);
        r.v = (uint16_t*) take(wide * 2);
        r.order = (int32_t*) take(N * 4);
        r.inv = (int32_t*) take(N * 4);
        r.pos = (int32_t*) take(N * 8);
        // the patches (planar picture, patch rows, their embedding), the adapter's widest product, the attention of all
        // the picture's rows at once up to kAttentionBytes, and room for a pass of at least 64 rows of the MLP and qkv
        uint64_t big = N * (3 * kPatch * kPatch * 4 + kPatchValues * 2 + (uint64_t) W * 4) + 1024;
        big = std::max(big, nm * std::max<uint64_t>(P, E) * 4);
        big = std::max(big, std::min<uint64_t>(kAttentionBytes, (uint64_t) H * N * N * 6));
        big = std::max(big, (uint64_t) H * N * 6);
        big = std::max<uint64_t>(big, 64 * std::max<uint64_t>((uint64_t) F * 6, (uint64_t) 3 * W * 4));
        r.big_bytes = align(big);
        r.big = take(r.big_bytes);
        r.bytes = o;
        return r;
    }
    // A diagnostic tap: `rows` x `width` values at `p` (BF16 when `bf16`) to dump/vision.NAME.ROWSxWIDTH.f32.
    void tap(const std::string& name, const void* p, bool bf16, int rows, int width) const {
        if (dump.empty()) return;
        const size_t n = (size_t) rows * width;
        std::vector<float> v(n);
        cudaStreamSynchronize(s);
        if (bf16) {
            std::vector<uint16_t> b(n);
            cudaMemcpy(b.data(), p, n * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < n; ++i) v[i] = bk::f32_from_bf16(b[i]);
        } else {
            cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost);
        }
        const std::string path = dump + "/vision." + name + "." + std::to_string(rows) + "x" + std::to_string(width) + ".f32";
        if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(v.data(), 4, n, f);
            std::fclose(f);
        }
    }
};

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;

uint64_t ImageEncoder::weights_bytes() const { return impl_ ? impl_->host_bytes : 0; }

uint64_t ImageEncoder::region_bytes() const { return impl_ ? impl_->carve(nullptr, Impl::max_patches()).bytes : 0; }

bool ImageEncoder::stage(const core::FileRange& projector, int text_width, float text_eps, const std::string& dump,
                         std::string& err) {
    vision::Mmproj mp;
    if (!mp.open(projector, err, "muse-glimmer-1.5")) return false;
    const vision::Hparams& hp = mp.hp();
    auto m = std::make_unique<Impl>();
    m->device = -1;
    m->W = hp.embd;
    m->F = hp.ffn;
    m->H = hp.heads;
    m->L = hp.layers;
    m->E = text_width;
    m->eps = hp.eps > 0 ? hp.eps : 1e-5f;
    m->text_eps = text_eps;
    m->dump = dump;
    for (int c = 0; c < 3; ++c) {
        m->mean[c] = hp.mean[c];
        m->std[c] = hp.std[c];
    }
    const int W = m->W, F = m->F, H = m->H, E = m->E;
    if (hp.patch != kPatch || hp.merge != 2 || H <= 0 || W <= 0 || W % H || (W / H) % 4 || m->L < 1 || m->L > 256 || F <= 0 ||
        hp.proj != E || !(hp.std[0] > 0 && hp.std[1] > 0 && hp.std[2] > 0)) {
        err = "a muse-glimmer-1.5 projector of a geometry this encoder does not run (patch " + std::to_string(hp.patch) +
              ", merge " + std::to_string(hp.merge) + ", width " + std::to_string(W) + ", heads " + std::to_string(H) +
              ", projection " + std::to_string(hp.proj) + " for a text width of " + std::to_string(E) + ")";
        return false;
    }
    m->hd = W / H;
    const int pp = 3 * kPatch * kPatch;
    const TensorRef* pos = mp.find("v.position_embd.weight");
    if (pos && pos->ne.size() == 2) m->side = (int) std::lround(std::sqrt((double) pos->ne[1]));
    if (!pos || pos->ne.size() != 2 || pos->ne[0] != W || m->side < 1 || (int64_t) m->side * m->side != pos->ne[1]) {
        err = "the projector's v.position_embd.weight is not a square table of the encoder's width";
        return false;
    }
    const TensorRef* mm0 = mp.find("mm.0.weight");
    if (mm0 && mm0->ne.size() == 2) m->P = (int) mm0->ne[1];
    const int P = m->P;
    for (const char* bias : {"v.patch_embd.bias", "mm.0.bias", "mm.1.bias", "mm.2.bias"})
        if (mp.find(bias)) {
            err = std::string("the projector has ") + bias + ", which the release's encoder has not";
            return false;
        }
    const TensorRef *patch0 = shaped(mp, "v.patch_embd.weight", {kPatch, kPatch, 3, W}, err), *patch1 = nullptr;
    const TensorRef* mm[3] = {};
    if (!patch0 || !(patch1 = shaped(mp, "v.patch_embd.weight.1", {kPatch, kPatch, 3, W}, err)) ||
        !(mm[0] = shaped(mp, "mm.0.weight", {4 * W, P}, err)) || !(mm[1] = shaped(mp, "mm.1.weight", {P, P}, err)) ||
        !(mm[2] = shaped(mp, "mm.2.weight", {P, E}, err)))
        return false;
    for (const TensorRef* t : {patch0, patch1, mm[0], mm[1], mm[2], pos})
        if (!readable(t, err)) return false;

    // the staging's layout
    uint64_t o = 0;
    auto slot = [&](uint64_t b) {
        const uint64_t at = o;
        o += align(b);
        return at;
    };
    m->g_patch = slot((uint64_t) W * kPatchValues * 2);
    m->g_pos = slot((uint64_t) m->side * m->side * W * 4);
    m->g_ln = slot((uint64_t) 4 * W * 4);
    m->g_inv = slot((uint64_t) m->hd / 4 * 4);
    m->g_mm[0] = slot((uint64_t) P * 4 * W * 2);
    m->g_mm[1] = slot((uint64_t) P * P * 2);
    m->g_mm[2] = slot((uint64_t) E * P * 2);
    m->g_bytes = o;
    struct Want {
        const char* name;
        int64_t in, out;
    };
    const Want mats[6] = {{"attn_q", W, W}, {"attn_k", W, W}, {"attn_v", W, W}, {"attn_out", W, W}, {"ffn_up", W, F}, {"ffn_down", F, W}};
    m->layers.resize((size_t) m->L);
    for (int l = 0; l < m->L; ++l) {
        Layer& ly = m->layers[(size_t) l];
        const std::string b = "v.blk." + std::to_string(l) + ".";
        ly.at = o;
        uint64_t lo = 0;
        for (int i = 0; i < 6; ++i) {
            const TensorRef* t = shaped(mp, b + mats[i].name + ".weight", {mats[i].in, mats[i].out}, err);
            if (!t || !readable(t, err)) return false;
            ly.mat[i] = {lo, (int) t->type, t->elems()};
            lo += align(t->bytes);
        }
        ly.small = lo;
        lo += align((uint64_t) (9 * W + F) * 4);
        ly.bytes = lo;
        o += lo;
        m->raw_bytes = std::max(m->raw_bytes, lo);
    }
    m->host_bytes = o;
    m->lay_bytes = (uint64_t) (4 * W + 2 * F) * W * 2;
    if (!cuda_ok(cudaHostAlloc((void**) &m->host, m->host_bytes, cudaHostAllocPortable), "pinning the encoder's weights", err))
        return false;

    // the vectors in fp32, the layers' matrices as stored
    float* ln = (float*) (m->host + m->g_ln);
    const TensorRef* t = nullptr;
    for (const auto& [name, at] : std::initializer_list<std::pair<const char*, int>>{
             {"v.pre_ln.weight", 0}, {"v.pre_ln.bias", 1}, {"v.post_ln.weight", 2}, {"v.post_ln.bias", 3}})
        if (!(t = shaped(mp, name, {W}, err)) || !to_f32(t, ln + (size_t) at * W, err)) return false;
    float* inv = (float*) (m->host + m->g_inv);
    // the release's rope_theta: llama.cpp's converter writes no key for it and its graph assumes 10000
    const float theta = (float) mp.meta("clip.vision.rope.freq_base", 10000.0);
    for (int i = 0; i < m->hd / 4; ++i)   // the release's fp32 inverse frequencies of its quarter-width axes
        inv[i] = 1.0f / std::pow(theta, (float) (2 * i) / (float) (m->hd / 2));
    for (int l = 0; l < m->L; ++l) {
        const Layer& ly = m->layers[(size_t) l];
        const std::string b = "v.blk." + std::to_string(l) + ".";
        uint8_t* dst = m->host + ly.at;
        for (int i = 0; i < 6; ++i) {
            const TensorRef* w = mp.find(b + mats[i].name + ".weight");
            std::memcpy(dst + ly.mat[i].at, w->data, w->bytes);
        }
        float* sm = (float*) (dst + ly.small);
        const std::pair<std::string, int64_t> vecs[] = {{"ln1.weight", W}, {"ln1.bias", W}, {"ln2.weight", W}, {"ln2.bias", W},
                                                        {"attn_q.bias", W}, {"attn_k.bias", W}, {"attn_v.bias", W},
                                                        {"attn_out.bias", W}, {"ffn_up.bias", F}, {"ffn_down.bias", W}};
        for (const auto& [name, n] : vecs) {
            if (!(t = shaped(mp, b + name, {n}, err)) || !to_f32(t, sm, err)) return false;
            sm += n;
        }
    }
    // the globals' matrices widened to BF16 on the card, by the same kernel the layers' are, and the position table in fp32
    if (!cuda_ok(cudaGetDevice(&m->device), "the encoder's card", err)) return false;
    {
        uint64_t most = 0;
        for (const TensorRef* g : {patch0, patch1, mm[0], mm[1], mm[2], pos}) most = std::max<uint64_t>(most, g->bytes);
        uint8_t* raw = nullptr;
        uint16_t* wide = nullptr;
        std::vector<uint16_t> back;
        bool ok = cuda_ok(cudaMalloc((void**) &raw, most), "staging the projector", err) &&
                  cuda_ok(cudaMalloc((void**) &wide, (uint64_t) std::max<int64_t>({mm[0]->elems(), mm[1]->elems(), mm[2]->elems(),
                                                                                    pos->elems(), patch0->elems()}) * 2),
                          "staging the projector", err);
        auto widen = [&](const TensorRef* g, uint16_t* out) {
            if (!ok) return;
            try {
                ok = cuda_ok(cudaMemcpy(raw, g->data, g->bytes, cudaMemcpyHostToDevice), "staging the projector", err);
                if (ok) v_to_bf16(raw, (int) g->type, g->elems(), wide, nullptr);
                ok = ok && cuda_ok(cudaMemcpy(out, wide, (size_t) g->elems() * 2, cudaMemcpyDeviceToHost), "staging the projector", err);
            } catch (const std::exception& e) {
                err = e.what();
                ok = false;
            }
        };
        for (int i = 0; i < 3; ++i) widen(mm[i], (uint16_t*) (m->host + m->g_mm[i]));
        // the patch embedding: a row of the first temporal slice's weights, then the second's
        back.resize((size_t) W * pp);
        uint16_t* patch = (uint16_t*) (m->host + m->g_patch);
        for (int s = 0; s < 2 && ok; ++s) {
            widen(s ? patch1 : patch0, back.data());
            for (int r = 0; ok && r < W; ++r)
                std::memcpy(patch + (size_t) r * kPatchValues + (size_t) s * pp, back.data() + (size_t) r * pp, (size_t) pp * 2);
        }
        if (ok && !(pos->type == (uint32_t) kGgmlF32 || pos->type == (uint32_t) kGgmlF16 || pos->type == (uint32_t) kGgmlBf16)) {
            back.resize((size_t) pos->elems());
            widen(pos, back.data());
            float* d = (float*) (m->host + m->g_pos);
            for (size_t i = 0; ok && i < back.size(); ++i) d[i] = bk::f32_from_bf16(back[i]);
        } else if (ok) {
            ok = to_f32(pos, (float*) (m->host + m->g_pos), err);
        }
        cudaFree(raw);
        cudaFree(wide);
        if (!ok) return false;
    }
    bool ok = cuda_ok(cudaStreamCreateWithFlags(&m->s, cudaStreamNonBlocking), "stream", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&m->cs, cudaStreamNonBlocking), "stream", err);
    for (int i = 0; ok && i < 2; ++i)
        ok = cuda_ok(cudaEventCreateWithFlags(&m->ready[i], cudaEventDisableTiming), "event", err) &&
             cuda_ok(cudaEventCreateWithFlags(&m->freed[i], cudaEventDisableTiming), "event", err);
    ok = ok && blas_ok(cublasCreate(&m->blas), "cublasCreate", err);
    if (!ok) return false;
    cublasSetStream(m->blas, m->s);
    cublasSetMathMode(m->blas, CUBLAS_DEFAULT_MATH);
    impl_ = std::move(m);
    return true;
}

void ImageEncoder::release() {
    if (!impl_ || !impl_->base) return;
    cudaSetDevice(impl_->device);
    cudaStreamSynchronize(impl_->s);
    cudaStreamSynchronize(impl_->cs);
    cudaFree(impl_->base);
    impl_->base = nullptr;
    impl_->held = 0;
    impl_->loaded = false;
}

bool ImageEncoder::encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err) {
    if (!impl_) {
        err = "no image encoder";
        return false;
    }
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err, vision::kMaxImagePixels, &alpha)) return false;
    if (!alpha.empty()) over_white(img, alpha);
    const ImagePlan p = plan_image(img.w, img.h);
    std::vector<float> planar;
    preprocess(img, p, impl_->mean, impl_->std, planar);
    if (!run(planar, p, rows, err)) return false;
    n_rows = p.rows();
    return true;
}

bool ImageEncoder::run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& out, std::string& err) {
    Impl& m = *impl_;
    const int gx = p.gx, gy = p.gy, n = gx * gy, nm = n / 4, W = m.W, F = m.F, E = m.E, P = m.P, H = m.H, hd = m.hd;
    if (gx < 2 || gy < 2 || gx % 2 || gy % 2 || n > Impl::max_patches() || planar.size() != (size_t) 3 * p.w() * p.h()) {
        err = "a picture outside the encoder's plan";
        return false;
    }
    if (!cuda_ok(cudaSetDevice(m.device), "the encoder's card", err)) return false;
    Impl::Region r = m.carve(nullptr, n);
    if (m.held < r.bytes) {
        release();
        if (!cuda_ok(cudaMalloc((void**) &m.base, r.bytes), "the encoder's buffers", err)) return false;
        m.held = r.bytes;
    }
    r = m.carve(m.base, n);
    cublasSetWorkspace(m.blas, r.ws, kCublasWorkspace);
    // the windows: the patches in window order, where each is in it, and its position (column + 1, row + 1)
    std::vector<int32_t> order, inv((size_t) n), pos((size_t) 2 * n);
    std::vector<int> spans;
    window_order(gx, gy, m.side, order, spans);
    for (int i = 0; i < n; ++i) {
        inv[(size_t) order[(size_t) i]] = i;
        pos[(size_t) 2 * i] = order[(size_t) i] % gx + 1;
        pos[(size_t) 2 * i + 1] = order[(size_t) i] / gx + 1;
    }
    const int full_span[1] = {n};
    cudaStream_t s = m.s;
    bool ok = true;
    const float one = 1.f, zero = 0.f, scale = 1.f / std::sqrt((float) hd);
    // Y[rows][out] (+)= X[rows][in] . Wt[out][in]^T, X and Wt BF16, Y fp32
    auto linear = [&](const void* X, const void* Wt, float* Y, int rows, int in, int outn, bool accumulate) {
        ok = ok && blas_ok(cublasGemmEx(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, outn, rows, in, &one, Wt, CUDA_R_16BF, in, X, CUDA_R_16BF,
                                        in, accumulate ? &one : &zero, Y, CUDA_R_32F, outn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                           "an encoder product", err);
    };
    const uint8_t* host_layers = m.host;
    auto fetch = [&](int l) {   // layer l into buffer l % 2 on the copy stream, once the layer before it there is done
        const int b = l & 1;
        const Layer& ly = m.layers[(size_t) l];
        if (l >= 2) cudaStreamWaitEvent(m.cs, m.freed[b], 0);
        ok = ok && cuda_ok(cudaMemcpyAsync(r.raw[b], host_layers + ly.at, ly.bytes, cudaMemcpyHostToDevice, m.cs), "streaming a layer", err);
        cudaEventRecord(m.ready[b], m.cs);
    };
    try {
        if (!m.loaded) {
            ok = cuda_ok(cudaMemcpyAsync(r.globals, m.host, m.g_bytes, cudaMemcpyHostToDevice, s), "the encoder's weights", err);
            m.loaded = ok;
        }
        if (ok) fetch(0);
        if (m.L > 1) fetch(1);
        ok = ok && cuda_ok(cudaMemcpyAsync(r.order, order.data(), (size_t) n * 4, cudaMemcpyHostToDevice, s), "the windows", err) &&
             cuda_ok(cudaMemcpyAsync(r.inv, inv.data(), (size_t) n * 4, cudaMemcpyHostToDevice, s), "the windows", err) &&
             cuda_ok(cudaMemcpyAsync(r.pos, pos.data(), (size_t) n * 8, cudaMemcpyHostToDevice, s), "the windows", err);
        const uint16_t* mm[3] = {(const uint16_t*) (r.globals + m.g_mm[0]), (const uint16_t*) (r.globals + m.g_mm[1]),
                                 (const uint16_t*) (r.globals + m.g_mm[2])};
        const float* ln = (const float*) (r.globals + m.g_ln);
        const float* inv_freq = (const float*) (r.globals + m.g_inv);
        // the patches: the planar picture, its patch rows, their embedding with the resampled positions; ln_pre into the
        // residual in window order
        {
            float* pl = (float*) r.big;
            uint16_t* rows = (uint16_t*) (r.big + align(planar.size() * 4));
            float* emb = (float*) ((uint8_t*) rows + align((uint64_t) n * kPatchValues * 2));
            ok = ok && cuda_ok(cudaMemcpyAsync(pl, planar.data(), planar.size() * 4, cudaMemcpyHostToDevice, s), "the picture", err);
            if (ok) v_patches(pl, gx, gy, kPatch, rows, s);
            linear(rows, r.globals + m.g_patch, emb, n, kPatchValues, W, false);
            if (ok) v_pos_embed(emb, (const float*) (r.globals + m.g_pos), m.side, gx, gy, W, s);
            m.tap("embed", emb, false, n, W);
            if (ok) v_layernorm(emb, r.order, ln, ln + W, n, W, m.eps, r.x, s);
            m.tap("ln_pre", r.x, false, n, W);
        }
        for (int l = 0; ok && l < m.L; ++l) {
            const int b = l & 1;
            const Layer& ly = m.layers[(size_t) l];
            cudaStreamWaitEvent(s, m.ready[b], 0);
            const uint8_t* R = r.raw[b];
            uint16_t* qkv_w = (uint16_t*) r.lay;
            uint16_t* out_w = qkv_w + (size_t) 3 * W * W;
            uint16_t* up_w = out_w + (size_t) W * W;
            uint16_t* down_w = up_w + (size_t) F * W;
            uint16_t* dst[6] = {qkv_w, qkv_w + (size_t) W * W, qkv_w + (size_t) 2 * W * W, out_w, up_w, down_w};
            for (int i = 0; i < 6; ++i) v_to_bf16(R + ly.mat[i].at, ly.mat[i].type, ly.mat[i].elems, dst[i], s);
            const float* sm = (const float*) (R + ly.small);
            const float *ln1 = sm, *ln2 = sm + 2 * W, *b_qkv = sm + 4 * W, *b_out = sm + 7 * W, *b_up = sm + 8 * W,
                        *b_down = sm + 8 * W + F;
            // attention: q, k, v (a pass of rows at a time through the big buffer), then over each window or the whole
            // picture, a pass of query rows at a time
            v_layernorm_bf16(r.x, nullptr, ln1, ln1 + W, n, W, kLayerEps, r.h, s);
            const int qkv_rows = (int) std::min<uint64_t>(n, r.big_bytes / ((uint64_t) 3 * W * 4));
            for (int r0 = 0; ok && r0 < n; r0 += qkv_rows) {
                const int rc = std::min(qkv_rows, n - r0);
                linear(r.h + (size_t) r0 * W, qkv_w, (float*) r.big, rc, W, 3 * W, false);
                if (ok) v_qkv_rope((const float*) r.big, b_qkv, r.pos + 2 * r0, inv_freq, rc, H, hd, r.q + (size_t) r0 * W,
                                   r.k + (size_t) r0 * W, r.v + (size_t) r0 * W, s);
            }
            const bool full = (l + 1) % 4 == 0 || l + 1 == m.L;
            const int* seg = full ? full_span : spans.data();
            const size_t segs = full ? 1 : spans.size();
            for (size_t si = 0, s0 = 0; ok && si < segs; s0 += (size_t) seg[si++]) {
                const int len = seg[si];
                const int qb = (int) std::clamp<uint64_t>(r.big_bytes / ((uint64_t) H * len * 6), 1, (uint64_t) len);
                for (int q0 = 0; ok && q0 < len; q0 += qb) {
                    const int rows = std::min(qb, len - q0);
                    float* sc = (float*) r.big;
                    uint16_t* pr = (uint16_t*) (r.big + (uint64_t) H * rows * len * 4);
                    const size_t qa = s0 + (size_t) q0;
                    ok = blas_ok(cublasGemmStridedBatchedEx(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, len, rows, hd, &scale, r.k + s0 * W,
                                                            CUDA_R_16BF, W, hd, r.q + qa * W, CUDA_R_16BF, W, hd, &zero, sc,
                                                            CUDA_R_32F, len, (long long) rows * len, H, CUBLAS_COMPUTE_32F,
                                                            CUBLAS_GEMM_DEFAULT),
                                 "the encoder's scores", err);
                    if (!ok) break;
                    v_softmax_bf16(sc, (int64_t) H * rows, len, pr, s);
                    ok = blas_ok(cublasGemmStridedBatchedEx(m.blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, rows, len, &one, r.v + s0 * W,
                                                            CUDA_R_16BF, W, hd, pr, CUDA_R_16BF, len, (long long) rows * len, &zero,
                                                            r.h + qa * W, CUDA_R_16BF, W, hd, H, CUBLAS_COMPUTE_32F,
                                                            CUBLAS_GEMM_DEFAULT),
                                 "the encoder's attention", err);
                }
            }
            linear(r.h, out_w, r.x, n, W, W, true);
            if (ok) v_add_bias(r.x, b_out, n, W, s);
            // the MLP a pass of rows at a time: up fp32, then its GELU BF16 after it
            v_layernorm_bf16(r.x, nullptr, ln2, ln2 + W, n, W, kLayerEps, r.h, s);
            const int mlp_rows = (int) std::min<uint64_t>(n, r.big_bytes / ((uint64_t) F * 6));
            for (int r0 = 0; ok && r0 < n; r0 += mlp_rows) {
                const int rc = std::min(mlp_rows, n - r0);
                float* up = (float*) r.big;
                uint16_t* act = (uint16_t*) (r.big + (uint64_t) rc * F * 4);
                linear(r.h + (size_t) r0 * W, up_w, up, rc, W, F, false);
                if (ok) v_gelu_bf16(up, b_up, rc, F, act, s);
                linear(act, down_w, r.x + (size_t) r0 * W, rc, F, W, true);
            }
            if (ok) v_add_bias(r.x, b_down, n, W, s);
            cudaEventRecord(m.freed[b], s);
            if (ok && l + 2 < m.L) fetch(l + 2);
            if (l == 0 || l == 3 || l + 1 == m.L)   // the first layer, the first over the whole picture, the last
                m.tap("layer." + std::to_string(l), r.x, false, n, W);
        }
        if (ok) {
            // ln_post back in raster order, the 2x2 shuffle, the adapter's two GELU layers, the projection, the norm
            v_layernorm_bf16(r.x, r.inv, ln + 2 * W, ln + 3 * W, n, W, m.eps, r.h, s);
            m.tap("ln_post", r.h, true, n, W);
            v_shuffle(r.h, gx, gy, W, r.q, s);
            m.tap("shuffle", r.q, true, nm, 4 * W);
            float* y = (float*) r.big;
            linear(r.q, mm[0], y, nm, 4 * W, P, false);
            if (ok) v_gelu_bf16(y, nullptr, nm, P, r.k, s);
            m.tap("fc1", r.k, true, nm, P);
            linear(r.k, mm[1], y, nm, P, P, false);
            if (ok) v_gelu_bf16(y, nullptr, nm, P, r.v, s);
            m.tap("fc2", r.v, true, nm, P);
            linear(r.v, mm[2], y, nm, P, E, false);
            m.tap("proj", y, false, nm, E);
            if (ok) v_rms(y, nm, E, m.text_eps, y, s);
            m.tap("out", y, false, nm, E);
            out.resize((size_t) nm * E);
            ok = ok && cuda_ok(cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s), "the rows", err) &&
                 cuda_ok(cudaStreamSynchronize(s), "the encoder", err);
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    cudaStreamSynchronize(s);
    cudaStreamSynchronize(m.cs);
    if (!ok) m.loaded = false;
    return ok;
}

}  // namespace granite::models::muse_glimmer
