#include "cell_image.hpp"
#include <cstdio>

using namespace granite::models::mistral5;

int main() {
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
    image[0].format=560;
    if (layout.compatible(image,0)) return 8;
    std::puts("mistral5 cell image: all passed");
}
