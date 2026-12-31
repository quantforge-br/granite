#include "cell_image.hpp"
#include <cstdio>

using namespace granite::models::mistral5;

int main() {
    struct Range { int layer, n; };
    const std::vector<Range> a{{0, 256}, {1, 240}}, b{{0, 256}, {1, 239}}, pieces{{0, 256}, {1, 230}, {1, 10}};
    const auto fp8 = cell_variant(KvFmt::Fp8, true, a);
    const auto peer = cell_variant(KvFmt::Fp8, false, a);
    if (fp8 == cell_variant(KvFmt::Int8, true, a) || fp8 == peer) return 14;
    if (peer == cell_variant(KvFmt::Fp8, false, b) || peer != cell_variant(KvFmt::Fp8, false, pieces)) return 15;
    if (fp8 != cell_variant(KvFmt::Fp8, true, b)) return 16;

    constexpr size_t layers=8, ctx=5000, prefix=4099, stride=layers*kv_row_bytes(KvFmt::Fp8);
    std::vector<uint8_t> kv(ctx*stride), idx(ctx*layers*kIdxRowBytes);
    std::vector<SdsaCache> caches(layers);
    for (size_t j=0; j<layers; ++j) {
        auto& c=caches[j];
        c.kv=kv.data()+j*kv_row_bytes(c.fmt);
        c.idx=idx.data()+j*ctx*kIdxRowBytes;
        c.cs=stride; c.idx_cs=kIdxRowBytes;
        std::fill_n(c.idx, ctx*kIdxRowBytes, uint8_t(j+1));
    }
    for (size_t i=0; i<kv.size(); ++i) kv[i]=uint8_t(i%251);
    CellImage layout{caches};
    CellImage::Image image;
    auto copy=[](void* d, const void* s, size_t n) { std::memcpy(d,s,n); return true; };
    if (!layout.save(image,prefix,copy) || image.size()!=layers+1 ||
        !layout.compatible(image,prefix) || layout.compatible(image,ctx)) return 1;
    std::fill(kv.begin(),kv.end(),255);
    std::fill(idx.begin(),idx.end(),255);
    // A reused host buffer can have a tail. Neither the tail nor a later layer's unused rows may be copied.
    for (auto& k:image) k.k.resize(k.k.size()+17,0);
    if (!layout.restore(image,prefix,copy)) return 2;
    for (size_t i=0; i<kv.size(); ++i)
        if (kv[i]!=(i<prefix*stride ? i%251 : 255)) return 3;
    for (size_t i=0; i<idx.size(); ++i) {
        const size_t row=i/kIdxRowBytes;
        if (idx[i]!=(row%ctx<prefix ? row/ctx+1 : 255)) return 4;
    }
    // The conversation store slices every table independently to the matched prefix.
    for (auto& k:image) { k.cells=2049; k.k.resize(k.cells*k.head_dim); }
    if (!layout.compatible(image,2049)) return 5;
    image.back().k.pop_back();
    if (layout.compatible(image,2049)) return 6;
    if (!layout.save(image,0,copy) || !layout.compatible(image,0) || !layout.restore(image,0,copy)) return 7;
    // BasinKV: the KV rows past the resident positions apart. The same image goes out of either layout into the other.
    constexpr size_t near=3000;
    std::vector<uint8_t> on(near*stride,255), ram((ctx-near)*stride,255);
    auto split=caches;
    for (size_t j=0; j<layers; ++j) {
        split[j].kv=on.data()+j*kv_row_bytes(KvFmt::Fp8);
        split[j].far=ram.data()+j*kv_row_bytes(KvFmt::Fp8);
        split[j].near=near;
    }
    for (size_t i=0; i<kv.size(); ++i) kv[i]=uint8_t(i%249);
    CellImage paged{split};
    CellImage::Image back;
    for (const size_t p : {size_t(17), near, prefix}) {
        if (!layout.save(image,p,copy) || !paged.compatible(image,p) || !paged.restore(image,p,copy)) return 9;
        for (size_t i=0; i<kv.size(); ++i)
            if ((i<near*stride ? on[i] : ram[i-near*stride])!=(i<p*stride ? i%249 : 255)) return 10;
        if (!paged.save(back,p,copy)) return 11;
        for (size_t i=0; i<image.size(); ++i) {
            std::vector<uint8_t> x(image[i].k.size()), y(back[i].k.size());
            const auto flat=[](auto& k, std::vector<uint8_t>& to) {
                k.visit(0,to.size(),[&](auto* in, size_t n, size_t off) { std::memcpy(to.data()+off,in,n); return true; });
            };
            flat(image[i].k,x); flat(back[i].k,y);
            if (x!=y) return 12;
        }
    }
    if (!layout.save(image,0,copy)) return 13;
    image[0].format=560;
    if (layout.compatible(image,0)) return 8;
    std::puts("mistral5 cell image: all passed");
}
