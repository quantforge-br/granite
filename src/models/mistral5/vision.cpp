// src/models/mistral5/vision.cpp - Mistral 5 image input: the release's preprocessing (mistral_common's image encoder)
// and the image encoder on the card, its products on cuBLAS (BF16 in, fp32 out), its weights streamed a layer at a time
// from page-locked RAM.
#include "models/mistral5/vision.hpp"

#include "granite/kernels/dense_ops.hpp"
#include "granite/log.hpp"
#include "granite/models/mistral5/kernels.hpp"
#include "granite/platform/file.hpp"
#include "granite/vision/mmproj.hpp"
#include "models/mistral5/pack.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace granite::models::mistral5 {

namespace {

constexpr int kTypeF32 = 0, kTypeF16 = 1, kTypeBF16 = 30;
constexpr int kCell = 28;                 // pixels a merged cell spans (14-pixel patches, 2x2)
constexpr int kQueryBlock = 256;          // the attention's query rows a pass
constexpr uint64_t kCublasWorkspace = 32ull << 20;
// mistral_common's DATASET_MEAN and DATASET_STD
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }

// cv2's cubic weights (a = -0.75), in float as cv2 computes them for float pictures
void cubic_weights(float x, float w[4]) {
    const float A = -0.75f;
    w[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    w[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    w[3] = 1.f - w[0] - w[1] - w[2];
}

struct Taps {
    std::vector<int> at;      // 4 source indices an output index, clamped (cv2's replicated border)
    std::vector<float> w;     // their weights
};

Taps taps(int src, int dst) {
    Taps t;
    t.at.resize((size_t) dst * 4);
    t.w.resize((size_t) dst * 4);
    const double scale = (double) src / (double) dst;
    for (int d = 0; d < dst; ++d) {
        float f = (float) ((d + 0.5) * scale - 0.5);
        const int s = (int) std::floor(f);
        f -= (float) s;
        cubic_weights(f, &t.w[(size_t) d * 4]);
        for (int k = 0; k < 4; ++k) t.at[(size_t) d * 4 + k] = std::clamp(s - 1 + k, 0, src - 1);
    }
    return t;
}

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

float f16_value(uint16_t h) {
    const int e = (h >> 10) & 31, f = h & 1023;
    const float v = e == 0 ? std::ldexp((float) f, -24) : e == 31 ? (f ? NAN : INFINITY) : std::ldexp((float) (f | 1024), e - 25);
    return (h & 0x8000) ? -v : v;
}

uint16_t bf16_round(float v) {   // nearest, ties to even
    const uint32_t u = std::bit_cast<uint32_t>(v);
    if (std::isnan(v)) return (uint16_t) ((u >> 16) | 0x40);
    return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

// A projector tensor's values into `dst`: BF16 words when `bf16` (F32 and F16 rounded to nearest even; `narrowed` counts
// those values, `changed` the ones the rounding moved), else fp32 (exact from all three types).
void copy_values(const vision::TensorRef& t, bool bf16, uint8_t* dst, uint64_t& narrowed, uint64_t& changed) {
    if ((int) t.type == (bf16 ? kTypeBF16 : kTypeF32)) {
        std::memcpy(dst, t.data, t.bytes);
        return;
    }
    const int64_t n = t.elems();
    const uint8_t* src = (const uint8_t*) t.data;
    for (int64_t i = 0; i < n; ++i) {
        float v;
        if (t.type == kTypeF32) {
            std::memcpy(&v, src + i * 4, 4);
        } else {
            uint16_t h;
            std::memcpy(&h, src + i * 2, 2);
            v = t.type == kTypeF16 ? f16_value(h) : std::bit_cast<float>((uint32_t) h << 16);
        }
        if (!bf16) {
            std::memcpy(dst + i * 4, &v, 4);
            continue;
        }
        const uint16_t b = bf16_round(v);
        changed += std::bit_cast<float>((uint32_t) b << 16) != v;
        std::memcpy(dst + i * 2, &b, 2);
    }
    if (bf16) narrowed += (uint64_t) n;
}

std::string dims(const std::vector<int64_t>& ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i) s += (i ? ", " : "") + std::to_string(ne[i]);
    return s + "]";
}

std::string type_name(uint32_t type) {
    switch (type) {
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 8: return "Q8_0";
        default: return "ggml type " + std::to_string(type);
    }
}

}  // namespace

ImagePlan plan_image(int w, int h, int image_size) {
    double fw = w, fh = h;
    const double ratio = std::max(fh / image_size, fw / image_size);
    if (ratio > 1) {   // Python's round: half to even
        fw = std::max(std::nearbyint(fw / ratio), 1.0);
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    ImagePlan p;
    p.cols = ((int) fw - 1) / kCell + 1;
    p.rows = ((int) fh - 1) / kCell + 1;
    return p;
}

void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar) {
    const int W = p.w(), H = p.h(), sw = src.w, sh = src.h;
    planar.assign((size_t) 3 * W * H, 0.f);
    std::vector<float> rows((size_t) sh * W * 3);   // the picture resized across, every source row
    if (W == sw && H == sh) {   // cv2 copies a picture already at its size
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = (float) src.rgb[i];
    } else {
        const Taps tx = taps(sw, W);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) {
                    const size_t b = (size_t) x * 4;
                    float v = 0.f;
                    for (int k = 0; k < 4; ++k) v += (float) src.rgb[((size_t) y * sw + tx.at[b + k]) * 3 + c] * tx.w[b + k];
                    rows[((size_t) y * W + x) * 3 + c] = v;
                }
    }
    const Taps ty = taps(sh, H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c) {
                float v = 0.f;
                if (H == sh && W == sw) {
                    v = rows[((size_t) y * W + x) * 3 + c];
                } else {   // cv2 resizes both ways once either side changes
                    const size_t b = (size_t) y * 4;
                    for (int k = 0; k < 4; ++k) v += rows[((size_t) ty.at[b + k] * W + x) * 3 + c] * ty.w[b + k];
                }
                float n = v / 255.f;
                n -= kMean[c];
                n /= kStd[c];
                planar[((size_t) c * H + y) * W + x] = n;
            }
}

// ---- the encoder

struct LayerSlices {
    uint64_t qkv = 0, out = 0, gate_up = 0, down = 0, attn_norm = 0, ffn_norm = 0, bytes = 0;
};

struct ImageEncoder::Impl {
    int W = 0, F = 0, heads = 0, hd = 0, patch = 0, image = 0, layers = 0, E = 0;
    float theta = 1e4f, eps = 1e-5f, merge_eps = 1e-5f;   // merge_eps: the norm before the patch merger
    LayerSlices ls;
    // the global tensors' offsets in `globals`
    uint64_t g_patch = 0, g_ln_pre = 0, g_pre_proj = 0, g_merger = 0, g_ad_in = 0, g_ad_out = 0, g_bytes = 0;
    uint8_t* host = nullptr;   // page-locked: globals then every layer's slices
    uint64_t host_bytes = 0;

    ~Impl() {
        if (host) cudaFreeHost(host);
    }
    int max_patches() const {
        const int side = (image - 1) / kCell + 1;
        return side * side * 4;
    }
    // Checks the shape against what the kernels run, then pins page-locked RAM laid out for it: the globals (the patch
    // embedding fp32, the norms fp32, the merger and the adapter BF16), then each layer's slices (q|k|v and gate|up fused).
    bool layout(int merge, std::string& err) {
        if (patch != 14 || merge != 2 || W <= 0 || W > 8192 || W % 256 || heads <= 0 || W % heads || W / heads != 128 ||
            F <= 0 || F > 32768 || layers <= 0 || layers > 64 || image <= 0 || image > 4096 || E <= 0) {
            err = "an image encoder this engine does not run (patch " + std::to_string(patch) + ", merge " +
                  std::to_string(merge) + ", width " + std::to_string(W) + ", " + std::to_string(heads) + " heads, " +
                  std::to_string(F) + " feed-forward, " + std::to_string(layers) + " layers, image " + std::to_string(image) +
                  "): it runs 14-pixel patches merged 2x2, heads of 128, a width a multiple of 256 up to 8192, a feed-forward "
                  "up to 32768, up to 64 layers and images up to 4096 pixels";
            return false;
        }
        hd = W / heads;
        const uint64_t pp = 3ull * patch * patch;
        uint64_t o = 0;
        auto take = [&](uint64_t b) {
            const uint64_t at = o;
            o += align(b);
            return at;
        };
        g_patch = take((uint64_t) W * pp * 4);
        g_ln_pre = take((uint64_t) W * 4);
        g_pre_proj = take((uint64_t) W * 4);
        g_merger = take((uint64_t) W * W * 4 * 2);
        g_ad_in = take((uint64_t) E * W * 2);
        g_ad_out = take((uint64_t) E * E * 2);
        g_bytes = o;
        o = 0;
        ls.qkv = take((uint64_t) 3 * W * W * 2);
        ls.out = take((uint64_t) W * W * 2);
        ls.gate_up = take((uint64_t) 2 * F * W * 2);
        ls.down = take((uint64_t) W * F * 2);
        ls.attn_norm = take((uint64_t) W * 4);
        ls.ffn_norm = take((uint64_t) W * 4);
        ls.bytes = o;
        host_bytes = g_bytes + (uint64_t) layers * ls.bytes;
        return cuda_ok(cudaHostAlloc((void**) &host, host_bytes, cudaHostAllocPortable), "pinning the encoder's weights", err);
    }
    // the work buffers of n patches, carved in order: each from the lent bytes while it fits there, else from `base`
    // (`bytes`: what base holds)
    struct Region {
        float* x;
        uint16_t *h, *q, *k, *v;
        uint8_t* big;
        uint64_t big_bytes;
        uint8_t* globals;
        uint8_t* layer[2];
        void* ws;
        uint64_t bytes;
    };
    Region carve(uint8_t* base, int n, Lent lent) const {
        Region r{};
        uint64_t o = 0, lo = 0;
        auto take = [&](uint64_t b) {
            b = align(b);
            const bool own = lo + b > lent.bytes;
            uint8_t* from = own ? base : lent.p;
            uint64_t& at = own ? o : lo;
            uint8_t* p = from ? from + at : nullptr;
            at += b;
            return p;
        };
        r.x = (float*) take((uint64_t) n * W * 4);
        r.h = (uint16_t*) take((uint64_t) n * W * 2);
        r.q = (uint16_t*) take((uint64_t) n * W * 2);
        r.k = (uint16_t*) take((uint64_t) n * W * 2);
        r.v = (uint16_t*) take(std::max((uint64_t) n * W, (uint64_t) (n / 4) * E) * 2);   // the adapter's inner rows too
        r.big_bytes = std::max<uint64_t>((uint64_t) n * 3 * W * 4, (uint64_t) heads * std::min(n, kQueryBlock) * n * 6);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * 3 * patch * patch * 4 * 2);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * (E + 1024) * 4);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) F * 10);   // the MLP takes a row at least
        r.big = take(r.big_bytes);
        r.globals = take(g_bytes);
        r.layer[0] = take(ls.bytes);
        r.layer[1] = take(ls.bytes);
        r.ws = take(kCublasWorkspace);
        r.bytes = o;
        return r;
    }
};

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;

uint64_t ImageEncoder::weights_bytes() const { return impl_ ? impl_->host_bytes : 0; }

uint64_t ImageEncoder::region_bytes(uint64_t lent) const {
    return impl_ ? impl_->carve(nullptr, impl_->max_patches(), {nullptr, lent}).bytes : 0;
}

bool ImageEncoder::stage(const Pack& pack, int fd, std::string& err) {
    const Geometry& g = pack.geo;
    auto m = std::make_unique<Impl>();
    m->W = g.v_width;
    m->F = g.v_ff;
    m->heads = g.v_heads;
    m->patch = g.v_patch;
    m->image = g.v_image;
    m->layers = g.v_layers;
    m->E = g.n_embd;
    m->theta = g.v_theta;
    m->merge_eps = g.rms_eps;
    if (!m->layout(g.v_merge, err)) return false;
    const int W = m->W, F = m->F, E = m->E, pp = 3 * m->patch * m->patch;
    auto read = [&](const std::string& name, int type, uint64_t bytes, uint8_t* dst) {
        const TensorRef* t = pack.find(name);
        if (!t || t->type != type || t->bytes != bytes) {
            err = name + ": missing or not of the encoder's shape";
            return false;
        }
        if (!platform::pread_all(fd, dst, bytes, t->offset)) {
            err = "reading " + name + " failed";
            return false;
        }
        return true;
    };
    uint8_t* G = m->host;
    if (!read("v.patch_embd", kTypeBF16, (uint64_t) W * pp * 2, G + m->g_patch) ||
        !read("v.ln_pre", kTypeF32, (uint64_t) W * 4, G + m->g_ln_pre) ||
        !read("v.pre_proj_norm", kTypeF32, (uint64_t) W * 4, G + m->g_pre_proj) ||
        !read("v.merger", kTypeBF16, (uint64_t) W * W * 4 * 2, G + m->g_merger) ||
        !read("v.adapter_in", kTypeBF16, (uint64_t) E * W * 2, G + m->g_ad_in) ||
        !read("v.adapter_out", kTypeBF16, (uint64_t) E * E * 2, G + m->g_ad_out))
        return false;
    {   // the patch embedding widened in place, from the end
        const uint16_t* s = (const uint16_t*) (G + m->g_patch);
        float* d = (float*) (G + m->g_patch);
        for (uint64_t i = (uint64_t) W * pp; i-- > 0;) d[i] = std::bit_cast<float>((uint32_t) s[i] << 16);
    }
    const LayerSlices& ls = m->ls;
    for (int l = 0; l < m->layers; ++l) {
        uint8_t* base = G + m->g_bytes + (uint64_t) l * ls.bytes;
        const std::string b = "v.blk." + std::to_string(l) + ".";
        if (!read(b + "attn_qkv", kTypeBF16, (uint64_t) 3 * W * W * 2, base + ls.qkv) ||
            !read(b + "attn_out", kTypeBF16, (uint64_t) W * W * 2, base + ls.out) ||
            !read(b + "ffn_gate_up", kTypeBF16, (uint64_t) 2 * F * W * 2, base + ls.gate_up) ||
            !read(b + "ffn_down", kTypeBF16, (uint64_t) W * F * 2, base + ls.down) ||
            !read(b + "attn_norm", kTypeF32, (uint64_t) W * 4, base + ls.attn_norm) ||
            !read(b + "ffn_norm", kTypeF32, (uint64_t) W * 4, base + ls.ffn_norm))
            return false;
    }
    impl_ = std::move(m);
    return true;
}

bool ImageEncoder::stage(const std::string& projector, int n_embd, std::string& err) {
    vision::Mmproj mp;
    if (!mp.open(core::FileRange(projector), err, "pixtral")) return false;
    const vision::Hparams& hp = mp.hp();
    auto m = std::make_unique<Impl>();
    m->W = hp.embd;
    m->F = hp.ffn;
    m->heads = hp.heads;
    m->patch = hp.patch;
    m->layers = hp.layers;
    m->E = hp.proj;
    // mistral_common's limit on a picture's longer side, which llama.cpp states apart from the tower's own size
    m->image = (int) mp.meta("clip.vision.preproc_image_size", hp.image_size);
    m->theta = (float) mp.meta("clip.rope.freq_base", 1e4);
    const std::vector<double>* eps = mp.meta("clip.vision.attention.layer_norm_epsilon");
    if (!eps || eps->size() != 1) {
        err = "the projector states no clip.vision.attention.layer_norm_epsilon";
        return false;
    }
    m->eps = m->merge_eps = (float) (*eps)[0];   // llama.cpp's merger norm takes the tower's
    if (!(m->eps > 0.0f && std::isfinite(m->eps) && m->theta > 0.0f && std::isfinite(m->theta))) {
        err = "a projector whose clip.rope.freq_base or layer_norm_epsilon is not a positive number";
        return false;
    }
    if (hp.proj != n_embd) {
        err = "the projector ends at width " + std::to_string(hp.proj) + ", the model's is " + std::to_string(n_embd);
        return false;
    }
    if ((int) mp.meta("clip.vision.attention.head_count_kv", hp.heads) != hp.heads) {
        err = "a projector with fewer key and value heads than query heads";
        return false;
    }
    if (mp.meta("clip.use_silu", 0) != 1 || mp.meta("clip.use_gelu", 0) != 0) {
        err = "a projector whose MLP is not SiLU-gated (clip.use_silu)";
        return false;
    }
    for (int c = 0; c < 3; ++c)
        if (hp.mean[c] != kMean[c] || hp.std[c] != kStd[c]) {
            err = "a projector with other image statistics than mistral_common's (clip.vision.image_mean, image_std)";
            return false;
        }
    if (!m->layout((int) mp.meta("clip.vision.spatial_merge_size", 0), err)) return false;
    std::vector<std::string> unused = {"v.patch_embd.bias", "v.pre_ln.bias", "mm.input_norm.bias", "mm.patch_merger.bias",
                                       "mm.1.bias", "mm.2.bias"};
    for (int l = 0; l < m->layers; ++l)
        for (const char* s : {"attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_out.bias", "ffn_gate.bias", "ffn_up.bias",
                              "ffn_down.bias", "ln1.bias", "ln2.bias", "attn_q_norm.weight", "attn_k_norm.weight"})
            unused.push_back("v.blk." + std::to_string(l) + "." + s);
    for (const std::string& n : unused)
        if (mp.find(n)) {
            err = "the projector has " + n + ", which this encoder does not run";
            return false;
        }
    const int64_t W = m->W, F = m->F, E = m->E, P = m->patch;
    uint64_t narrowed = 0, changed = 0;
    auto put = [&](const std::string& name, const std::vector<int64_t>& ne, bool bf16, uint8_t* dst) {
        const vision::TensorRef* t = mp.find(name);
        if (!t) {
            err = "the projector has no " + name;
            return false;
        }
        if (t->ne != ne) {
            err = name + " is " + dims(t->ne) + ", the encoder takes " + dims(ne);
            return false;
        }
        if (t->type != kTypeF32 && t->type != kTypeF16 && t->type != kTypeBF16) {
            err = name + " is " + type_name(t->type) + ": this encoder reads F32, F16 and BF16 projectors";
            return false;
        }
        copy_values(*t, bf16, dst, narrowed, changed);
        return true;
    };
    uint8_t* G = m->host;
    if (!put("v.patch_embd.weight", {P, P, 3, W}, false, G + m->g_patch) || !put("v.pre_ln.weight", {W}, false, G + m->g_ln_pre) ||
        !put("mm.input_norm.weight", {W}, false, G + m->g_pre_proj) ||
        !put("mm.patch_merger.weight", {4 * W, W}, true, G + m->g_merger) || !put("mm.1.weight", {W, E}, true, G + m->g_ad_in) ||
        !put("mm.2.weight", {E, E}, true, G + m->g_ad_out))
        return false;
    // llama.cpp keeps Pixtral's q and k rows in the release's order (it permutes Hugging Face's rotate-half rows back):
    // the interleaved pairs v_qkv_rope turns, so they are taken as they are
    const LayerSlices& ls = m->ls;
    const uint64_t sq = (uint64_t) W * W * 2, sf = (uint64_t) F * W * 2;
    for (int l = 0; l < m->layers; ++l) {
        uint8_t* base = G + m->g_bytes + (uint64_t) l * ls.bytes;
        const std::string b = "v.blk." + std::to_string(l) + ".";
        if (!put(b + "attn_q.weight", {W, W}, true, base + ls.qkv) || !put(b + "attn_k.weight", {W, W}, true, base + ls.qkv + sq) ||
            !put(b + "attn_v.weight", {W, W}, true, base + ls.qkv + 2 * sq) ||
            !put(b + "attn_out.weight", {W, W}, true, base + ls.out) ||
            !put(b + "ffn_gate.weight", {W, F}, true, base + ls.gate_up) ||
            !put(b + "ffn_up.weight", {W, F}, true, base + ls.gate_up + sf) ||
            !put(b + "ffn_down.weight", {F, W}, true, base + ls.down) || !put(b + "ln1.weight", {W}, false, base + ls.attn_norm) ||
            !put(b + "ln2.weight", {W}, false, base + ls.ffn_norm))
            return false;
    }
    if (narrowed)
        log::info("granite mistral5", "--mmproj: %llu F16/F32 matrix values rounded to BF16, %llu of them changed",
                  (unsigned long long) narrowed, (unsigned long long) changed);
    impl_ = std::move(m);
    return true;
}

bool ImageEncoder::encode(const uint8_t* data, size_t bytes, const float* brk, const float* end, std::vector<float>& rows,
                          int& n_rows, std::string& err, Lent lent) {
    if (!impl_) {
        err = "no image encoder";
        return false;
    }
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err, vision::kMaxImagePixels, &alpha)) return false;
    if (!alpha.empty()) {   // a transparent picture over white, as PIL's paste with its alpha as the mask
        for (size_t i = 0; i < alpha.size(); ++i)
            for (int c = 0; c < 3; ++c) {
                const int a = alpha[i], s = img.rgb[i * 3 + c];
                const int t = 255 * (255 - a) + s * a + 128;
                img.rgb[i * 3 + c] = (uint8_t) (((t >> 8) + t) >> 8);
            }
    }
    const ImagePlan p = plan_image(img.w, img.h, impl_->image);
    std::vector<float> planar;
    preprocess(img, p, planar);
    std::vector<float> cells;
    if (!run(planar, p, cells, err, lent)) return false;
    const int E = impl_->E;
    n_rows = p.block_rows();
    rows.resize((size_t) n_rows * E);
    float* o = rows.data();
    for (int y = 0; y < p.rows; ++y) {
        std::memcpy(o, cells.data() + (size_t) y * p.cols * E, (size_t) p.cols * E * 4);
        o += (size_t) p.cols * E;
        std::memcpy(o, y + 1 == p.rows ? end : brk, (size_t) E * 4);
        o += E;
    }
    return true;
}

bool ImageEncoder::run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& out, std::string& err,
                       Lent lent) {
    const Impl& m = *impl_;
    const int gx = p.cols * 2, gy = p.rows * 2, n = gx * gy, W = m.W, F = m.F, E = m.E, H = m.heads, hd = m.hd;
    const int pp = 3 * m.patch * m.patch, nm = n / 4;
    if (p.cols < 1 || p.rows < 1 || n > m.max_patches() || planar.size() != (size_t) 3 * p.w() * p.h()) {
        err = "a picture outside the encoder's plan";
        return false;
    }
    Impl::Region r = m.carve(nullptr, n, lent);
    uint8_t* base = nullptr;
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ready[2] = {}, freed[2] = {};
    cublasHandle_t blas = nullptr;
    bool ok = (!r.bytes || cuda_ok(cudaMalloc((void**) &base, r.bytes), "the encoder's buffers", err)) &&
              cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream", err);
    for (int i = 0; ok && i < 2; ++i)
        ok = cuda_ok(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming), "event", err) &&
             cuda_ok(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming), "event", err);
    ok = ok && blas_ok(cublasCreate(&blas), "cublasCreate", err);
    if (ok) {
        r = m.carve(base, n, lent);
        cublasSetStream(blas, s);
        cublasSetWorkspace(blas, r.ws, kCublasWorkspace);
        cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH);
    }
    const float one = 1.f, zero = 0.f;
    // Y[rows][out] (+)= X[rows][in] . Wt[out][in]^T; X, Wt of type `in_t`, Y of type `out_t`
    auto linear = [&](const void* X, const void* Wt, void* Y, int rows_, int in, int outn, cudaDataType in_t,
                      cudaDataType out_t, bool accumulate) {
        ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, outn, rows_, in, &one, Wt, in_t, in, X, in_t, in,
                                        accumulate ? &one : &zero, Y, out_t, outn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                           "an encoder product", err);
        return ok;
    };
    const uint8_t* host_layers = m.host + m.g_bytes;
    auto fetch = [&](int l) {   // layer l into buffer l % 2 on the copy stream, once the layer before it there is done
        const int b = l & 1;
        if (l >= 2) cudaStreamWaitEvent(cs, freed[b], 0);
        ok = ok && cuda_ok(cudaMemcpyAsync(r.layer[b], host_layers + (uint64_t) l * m.ls.bytes, m.ls.bytes,
                                           cudaMemcpyHostToDevice, cs), "streaming a layer", err);
        cudaEventRecord(ready[b], cs);
    };
    try {
        if (ok) {
            ok = cuda_ok(cudaMemcpyAsync(r.globals, m.host, m.g_bytes, cudaMemcpyHostToDevice, s), "the encoder's weights", err);
            if (m.layers > 0) fetch(0);
            if (m.layers > 1) fetch(1);
            // the patches: planar in the big buffer's second half, its rows in the first
            float* rowsf = (float*) r.big;
            float* pl = rowsf + (size_t) n * pp;
            ok = ok && cuda_ok(cudaMemcpyAsync(pl, planar.data(), planar.size() * 4, cudaMemcpyHostToDevice, s), "the picture", err);
            if (ok) v_patches(pl, gx, gy, m.patch, rowsf, s);
            ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, W, n, pp, &one, r.globals + m.g_patch, CUDA_R_32F, pp,
                                            rowsf, CUDA_R_32F, pp, &zero, pl, CUDA_R_32F, W, CUBLAS_COMPUTE_32F,
                                            CUBLAS_GEMM_DEFAULT),
                               "the patch embedding", err);
            if (ok) kernels::rms_norm_rows(pl, (const float*) (r.globals + m.g_ln_pre), r.x, n, W, m.eps, s);
        }
        for (int l = 0; ok && l < m.layers; ++l) {
            const int b = l & 1;
            cudaStreamWaitEvent(s, ready[b], 0);
            const uint8_t* L = r.layer[b];
            const uint16_t* qkv_w = (const uint16_t*) (L + m.ls.qkv);
            float* qkv = (float*) r.big;
            v_rms_bf16(r.x, (const float*) (L + m.ls.attn_norm), n, W, m.eps, r.h, s);
            if (!linear(r.h, qkv_w, qkv, n, W, 3 * W, CUDA_R_16BF, CUDA_R_32F, false)) break;
            v_qkv_rope(qkv, n, gx, H, hd, m.theta, r.q, r.k, r.v, s);
            // attention a block of queries at a time: scores [H][qb][n] fp32, then probabilities BF16 after them
            for (int q0 = 0; ok && q0 < n; q0 += kQueryBlock) {
                const int qb = std::min(kQueryBlock, n - q0);
                float* sc = (float*) r.big;
                uint16_t* pr = (uint16_t*) (r.big + (uint64_t) H * qb * n * 4);
                const float scale = 1.f / std::sqrt((float) hd);
                ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, qb, hd, &scale, r.k, CUDA_R_16BF, W,
                                                        hd, r.q + (size_t) q0 * W, CUDA_R_16BF, W, hd, &zero, sc, CUDA_R_32F, n,
                                                        (long long) qb * n, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                             "the encoder's scores", err);
                if (!ok) break;
                v_softmax_bf16(sc, (int64_t) H * qb, n, pr, s);
                ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, qb, n, &one, r.v, CUDA_R_16BF, W, hd,
                                                        pr, CUDA_R_16BF, n, (long long) qb * n, &zero, r.h + (size_t) q0 * W,
                                                        CUDA_R_16BF, W, hd, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                             "the encoder's attention", err);
            }
            if (!linear(r.h, L + m.ls.out, r.x, n, W, W, CUDA_R_16BF, CUDA_R_32F, true)) break;
            v_rms_bf16(r.x, (const float*) (L + m.ls.ffn_norm), n, W, m.eps, r.h, s);
            // the MLP a chunk of rows at a time: gate|up fp32, then the gated product BF16 after it
            const int chunk = (int) std::max<uint64_t>(1, std::min<uint64_t>(n, r.big_bytes / ((uint64_t) F * 10)));
            for (int r0 = 0; ok && r0 < n; r0 += chunk) {
                const int rc = std::min(chunk, n - r0);
                float* gu = (float*) r.big;
                uint16_t* act = (uint16_t*) (r.big + (uint64_t) rc * 2 * F * 4);
                if (!linear(r.h + (size_t) r0 * W, L + m.ls.gate_up, gu, rc, W, 2 * F, CUDA_R_16BF, CUDA_R_32F, false)) break;
                v_swiglu(gu, rc, F, act, s);
                if (!linear(act, L + m.ls.down, r.x + (size_t) r0 * W, rc, F, W, CUDA_R_16BF, CUDA_R_32F, true)) break;
            }
            cudaEventRecord(freed[b], s);
            if (ok && l + 2 < m.layers) fetch(l + 2);
        }
        if (ok) {
            // the 2x2 merge, then the adapter: gelu(x . in^T) . out^T
            v_rms_bf16(r.x, (const float*) (r.globals + m.g_pre_proj), n, W, m.merge_eps, r.h, s);
            v_unfold2(r.h, gx, gy, W, r.q, s);
            linear(r.q, r.globals + m.g_merger, r.k, nm, 4 * W, W, CUDA_R_16BF, CUDA_R_16BF, false);
            float* a = (float*) r.big;
            linear(r.k, r.globals + m.g_ad_in, a, nm, W, E, CUDA_R_16BF, CUDA_R_32F, false);
            if (ok) v_gelu_bf16(a, (int64_t) nm * E, r.v, s);
            float* y = a + (size_t) nm * E;
            linear(r.v, r.globals + m.g_ad_out, y, nm, E, E, CUDA_R_16BF, CUDA_R_32F, false);
            out.resize((size_t) nm * E);
            ok = ok && cuda_ok(cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s), "the rows", err) &&
                 cuda_ok(cudaStreamSynchronize(s), "the encoder", err);
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (s) cudaStreamSynchronize(s);
    if (cs) cudaStreamSynchronize(cs);
    if (blas) cublasDestroy(blas);
    for (int i = 0; i < 2; ++i) {
        if (ready[i]) cudaEventDestroy(ready[i]);
        if (freed[i]) cudaEventDestroy(freed[i]);
    }
    if (s) cudaStreamDestroy(s);
    if (cs) cudaStreamDestroy(cs);
    if (base) cudaFree(base);
    return ok;
}

}  // namespace granite::models::mistral5
