// tests/core/pack_sections_test.cpp - the dense pool and the hc_fp8 table of a real pack, checked against the file's
// own bytes.  Every row of the dense index is loaded through WeightTable and compared, value by value, with the bytes
// its row says it came from: copies equal, BF16 held in F32 as its high halves, F16 scale planes widened exactly to
// F32.  Every hc_fp8 record lies inside its section, and the sections the pack names are found.
//
//   pack_sections_test PACK.granite
//
// Exit 77 (skipped) without a pack or a GPU.
#include "granite/core/model_file.hpp"
#include "granite/core/weights.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("pack_sections %-60s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ffu, bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 127 - 15 + 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            bits = s | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// Whether the device bytes of `w` are what its source bytes say.
bool row_matches(const granite::core::WeightRef& w, const std::vector<uint8_t>& src, const std::vector<uint8_t>& dev) {
    using granite::core::WeightKind;
    if (w.kind == WeightKind::Bf16InF32 && src.size() == dev.size() * 2) {
        for (size_t i = 0; i < dev.size() / 2; ++i)
            if (std::memcmp(&dev[2 * i], &src[4 * i + 2], 2) != 0) return false;
        return true;
    }
    if (w.kind == WeightKind::F16InF32 && src.size() == dev.size() * 2) {   // rounded to F16: within half an F16 step
        for (size_t i = 0; i < dev.size() / 2; ++i) {
            float x;
            std::memcpy(&x, &src[4 * i], 4);
            const float y = f16_to_f32(((const uint16_t*) dev.data())[i]);
            if (std::fabs(y - x) > std::fabs(x) * (1.0f / 2048.0f) + 6e-8f) return false;
        }
        return true;
    }
    if (w.quantized() && w.scales_fp16) {
        if (std::memcmp(dev.data(), src.data(), w.codes_bytes) != 0) return false;
        const uint16_t* hs = (const uint16_t*) (src.data() + w.codes_bytes);
        const float* fs = (const float*) (dev.data() + w.codes_bytes);
        for (uint64_t i = 0; i < w.scales_bytes / 4; ++i) {
            const float want = f16_to_f32(hs[i]);
            if (std::memcmp(&fs[i], &want, 4) != 0) return false;
        }
        const uint64_t tail = w.offset_bytes;
        return tail == 0 || std::memcmp(dev.data() + w.codes_bytes + w.scales_bytes,
                                        src.data() + w.codes_bytes + w.scales_bytes / 2, tail) == 0;
    }
    return src.size() == dev.size() && std::memcmp(src.data(), dev.data(), src.size()) == 0;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace granite::core;
    if (argc < 2 || !FileRange(argv[1]).exists()) {
        std::printf("pack_sections_test: no pack given, skipped\n");
        return 77;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("pack_sections_test: no GPU, skipped\n");
        return 77;
    }
    ModelFile mf;
    std::string err;
    if (!mf.open(argv[1], err) || !mf.load_meta(err)) {
        std::printf("pack_sections_test: %s\n", err.c_str());
        return 1;
    }
    ModelSources src;
    model_sources(mf, src);
    check(!src.dense.empty() && !src.dense_index.empty(), "the dense pool and its index are found");
    check(!src.dflash2.empty() == (mf.meta().get("dflash2") != nullptr), "the dflash2 section is found when meta maps it");

    // the hc_fp8 table
    const bool hc_ok = hc_fp8_read(mf, err);
    check(hc_ok, "meta.hc_fp8 reads (" + err + ")");
    const FileRange hr = mf.range("hc_fp8");
    bool inside = true;
    for (const auto& [name, c] : hc_fp8_all())
        inside = inside && c.path == mf.path() && c.codes >= hr.offset && c.codes + (uint64_t) c.rows * c.cols <= hr.offset + hr.bytes &&
                 c.scales >= hr.offset && c.scales + (uint64_t) c.rows * 2 <= hr.offset + hr.bytes &&
                 hc_fp8_find(name, (int) c.rows, (int) c.cols) == &c && hc_fp8_find(name, (int) c.rows + 1, (int) c.cols) == nullptr;
    std::printf("  hc_fp8: %zu matrices\n", hc_fp8_all().size());
    check(mf.meta().get("hc_fp8") == nullptr || (hc_fp8_loaded() && inside), "every hc_fp8 matrix lies inside its section");

    // the dense pool, row by row against the file
    const PackFiles pack = PackFiles::from(src);
    uint64_t pool = 0;
    const bool pool_ok = WeightTable::pool_bytes(pack, pool, err);
    check(pool_ok, "the pool size reads (" + err + ")");
    void* arena = nullptr;
    if (pool == 0 || cudaMalloc(&arena, pool) != cudaSuccess) {
        std::printf("pack_sections_test: cannot allocate %llu bytes\n", (unsigned long long) pool);
        return 1;
    }
    // the rows that only carry a shape (another form serves them: the int8 or GGUF copy) are skipped, as a model does
    std::set<std::string> skip;
    std::vector<uint8_t> index;
    if (read_range(pack.index, index, err)) {
        std::istringstream in(std::string((const char*) index.data(), index.size()));
        for (std::string line; std::getline(in, line);) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream f(line);
            std::string name;
            uint64_t v[9] = {};
            f >> name;
            for (uint64_t& x : v) f >> x;
            if (v[8] != 0 && v[5] == 0) skip.insert(name);   // code_bits set, no destination bytes
        }
    }
    std::printf("  dense: %zu rows only carry a shape\n", skip.size());
    if (!WeightTable::pool_bytes(pack, pool, err, &skip)) std::printf("  %s\n", err.c_str());
    WeightTable table;
    const bool loaded = table.load(pack, arena, pool, err, &skip, false);
    check(loaded, "the dense pool loads (" + err + ")");
    size_t rows = 0, matched = 0, kinds[4] = {0, 0, 0, 0};
    for (const auto& [name, w] : table.all()) {
        if (!w.resident) continue;
        ++rows;
        std::vector<uint8_t> s(w.src_bytes), d(w.bytes);
        if (!read_range_at(pack.files[w.file_id], w.src_off, s.data(), s.size(), err) ||
            cudaMemcpy(d.data(), w.data, d.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::printf("  %s: cannot read (%s)\n", name.c_str(), err.c_str());
            continue;
        }
        if (row_matches(w, s, d)) {
            ++matched;
            ++kinds[(int) w.kind];
        } else {
            std::printf("  %s: kind %d, %llu file bytes, %llu device bytes differ\n", name.c_str(), (int) w.kind,
                        (unsigned long long) s.size(), (unsigned long long) d.size());
        }
    }
    std::printf("  dense: %zu rows, %.1f MiB (verbatim %zu, bf16-in-f32 %zu, f32 %zu, f16-in-f32 %zu)\n", rows,
                pool / 1048576.0, kinds[0], kinds[1], kinds[2], kinds[3]);
    check(rows > 0 && matched == rows, "every dense row holds the file's values");
    cudaFree(arena);
    std::printf("pack_sections_test: %s\n", failures ? "FAILED" : "0 failures");
    return failures ? 1 : 0;
}
