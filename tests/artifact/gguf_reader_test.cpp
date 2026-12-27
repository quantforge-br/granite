// tests/artifact/gguf_reader_test.cpp - the reader refuses what it cannot arbitrate (synthetic GGUF, no model,
// no GPU).
//
//   1. two tensors with distinct names: the file opens and find() sees both;
//   2. the same name twice: refused at open, and the error names the tensor and the file - GGUF has no
//      index to say which of the two a name means, and find() is first-match, so the alternative is a
//      lookup that silently picks by position;
//   3. a count, a length, an alignment or a tensor past the file: refused, before anything of that size is allocated.
//
// The fixture is a minimal GGUF v3 written here (header, no metadata, two F32[8] tensors, 32-byte
// alignment), so the test needs neither gguf-py nor a shard.  The file is closed before it is removed.
#include "granite/artifact/gguf_reader.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// A GGUF v3 file of F32[8] tensors named `names`, laid out 32 bytes apart from a 32-byte-aligned data start.
std::filesystem::path write_gguf(const std::vector<std::string>& names) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, names.size());  // n_tensors
    put<uint64_t>(b, 0);             // n_kv
    for (size_t i = 0; i < names.size(); ++i) {
        put_str(b, names[i]);
        put<uint32_t>(b, 1);         // n_dims
        put<uint64_t>(b, 8);
        put<uint32_t>(b, 0);         // F32
        put<uint64_t>(b, 32 * i);    // offset from data_start
    }
    b.resize((b.size() + 31) / 32 * 32 + 32 * names.size(), 0);
    const auto path = std::filesystem::temp_directory_path() / "gguf_reader_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
    return path;
}
}  // namespace

int main() {
    std::printf("gguf_reader_test\n");
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_k.weight"});
        std::string err;
        size_t n = 0;
        bool both = false;
        try {
            granite::GgufFile g(path.string());
            n = g.tensors().size();
            both = g.find("blk.0.attn_q.weight") && g.find("blk.0.attn_k.weight");
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.empty() && n == 2 && both, "distinct names: the file opens and find() sees both tensors");
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_q.weight"});
        std::string err;
        try {
            granite::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(!err.empty(), "the same name twice: refused at open");
        check(err.find("blk.0.attn_q.weight") != std::string::npos, "  the error names the tensor");
        check(err.find(path.filename().string()) != std::string::npos, "  the error names the file");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    {
        // the header's fields: n_tensors at 8, n_kv at 16, the first name's length at 24
        const auto refused = [](size_t at, uint64_t value) {
            const auto path = write_gguf({"blk.0.attn_q.weight"});
            std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp((std::streamoff) at);
            f.write(reinterpret_cast<const char*>(&value), sizeof value);
            f.close();
            std::string err;
            try {
                granite::GgufFile g(path.string());
            } catch (const std::runtime_error& e) {
                err = e.what();
            } catch (const std::exception& e) {
                std::printf("  (not the reader's own error: %s)\n", e.what());
            }
            std::filesystem::remove(path);
            return err.find("GGUF") != std::string::npos;
        };
        check(refused(8, uint64_t{1} << 40), "more tensors than the file can describe: refused");
        check(refused(8, ~uint64_t{0}), "  and at the largest count");
        check(refused(24, ~uint64_t{0}), "a name whose length wraps the position: refused");
        check(refused(24, ~uint64_t{0} - 31), "  and one that wraps it back into the file");
        // the 19 letters of the name at 32, then n_dims, the dimension at 55, the type and the offset at 67
        check(refused(55, 1 << 20), "a tensor longer than the file: refused");
        check(refused(55, uint64_t{1} << 62), "  and one whose bytes 64 bits do not count");
        check(refused(63, 8), "a row that is no whole number of its type's blocks: refused");
        check(refused(67, 64), "a tensor that starts past the end: refused");
        check(refused(67, ~uint64_t{0} - 31), "  and one whose end wraps back into the file");
    }
    for (const uint32_t align : {uint32_t{1} << 31, ~uint32_t{0}}) {
        std::vector<uint8_t> b;
        put<uint32_t>(b, 0x46554747u);
        put<uint32_t>(b, 3);
        put<uint64_t>(b, 0);
        put<uint64_t>(b, 1);
        put_str(b, "general.alignment");
        put<uint32_t>(b, 4);             // u32
        put<uint32_t>(b, align);
        b.resize(256, 0);
        const auto path = std::filesystem::temp_directory_path() / "gguf_reader_test.gguf";
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
        std::string err;
        try {
            granite::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.find("alignment") != std::string::npos, "an alignment larger than the file: refused");
    }
    std::printf(g_fail ? "gguf_reader_test: %d FAILED\n" : "gguf_reader_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
