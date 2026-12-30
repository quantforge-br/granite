// tests/core/conversation_store_test.cpp - parked conversations on disk (core/conversation_store.hpp): a round trip in
// blocks, a match whose conversation has gone, reads while the writer evicts, a damaged block two conversations share, and
// damaged files.  Host memory only.
#include "granite/core/conversation_store.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace granite::core;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() / ("granite-conversation-store-test-" +
                                            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

constexpr int64_t kBlockCells = 4096;   // the store's cells a block file
constexpr int64_t kCellBytes = 64;
constexpr uint64_t kNoCap = ~0ull;
// where a file's header holds its counts, and the header's own size (its hash comes last)
constexpr size_t kVersionAt = 8, kImagesAt = 232, kBlockCellsAt = 256, kSectionsAt = 20, kTableHashAt = 312, kHeaderBytes = 336;
// the section table, a record's size, and where a record holds its numbers
constexpr size_t kTableAt = 4096, kSectionBytes = 96, kMetaAt = 32;
constexpr uint32_t kStateA = 10, kStateB = 11, kKvShape = 20, kKvRates = 26;   // kinds of sections

std::vector<int32_t> tokens(int seed, int64_t n) {
    std::vector<int32_t> v((size_t) n);
    for (int64_t i = 0; i < n; ++i) v[(size_t) i] = (int32_t) (seed * 1000003 + i * 7);
    return v;
}

// a conversation of one K/V layer whose bytes follow from its seed
SavedConversation image(int seed, int64_t n) {
    SavedConversation s;
    s.live.ids = tokens(seed, n);
    s.live.state_a.assign(1000, (uint8_t) seed);
    s.layer_hi = 1;
    ConversationKv kv;
    kv.heads = 1;
    kv.head_dim = kCellBytes;
    kv.page_size = 256;
    kv.cells = (n + 255) / 256 * 256;
    ConversationBuffer* to[2] = {&kv.k, &kv.v};
    for (int b = 0; b < 2; ++b) {
        to[b]->resize_for_overwrite((size_t) (kv.cells * kCellBytes));
        to[b]->visit(0, to[b]->size(), [&](uint8_t* p, size_t c, size_t at) {
            for (size_t i = 0; i < c; ++i) p[i] = (uint8_t) ((at + i) * 31 + (size_t) seed + (size_t) b);
            return true;
        });
    }
    s.kv.push_back(std::move(kv));
    return s;
}

std::vector<int32_t> prompt_after(const SavedConversation& s) {
    std::vector<int32_t> p = s.live.ids;
    p.push_back(-1);
    return p;
}

ConversationStore::Match match(const ConversationStore& store, const std::vector<int32_t>& prompt, int64_t edit_from = -1) {
    return store.best(prompt.data(), prompt.size(), {}, edit_from);
}

bool same(const SavedConversation& a, const SavedConversation& b) {
    return a.live.ids == b.live.ids && a.live.state_a == b.live.state_a && a.kv.size() == b.kv.size() &&
           a.kv[0].k == b.kv[0].k && a.kv[0].v == b.kv[0].v;
}

size_t files_in(const fs::path& dir) {
    size_t n = 0;
    for (const auto& f : fs::directory_iterator(dir)) n += f.is_regular_file() ? 1 : 0;
    return n;
}

fs::path conversation_file(const fs::path& dir) {   // `<16 hex>-<16 hex>.bcs`; a block's or state's name is one longer
    for (const auto& f : fs::directory_iterator(dir))
        if (f.path().filename().string().size() == 37) return f.path();
    return {};
}

void round_trip() {
    TempDir dir;
    std::string err;
    const SavedConversation a = image(1, 3 * kBlockCells + 100);
    {
        ConversationStore store;
        check(store.open(dir.path.string(), 42, kNoCap, err), "a store opens on an empty folder");
        check(store.put(image(1, 3 * kBlockCells + 100), kNoCap), "a conversation is queued");
        SavedConversation out;
        check(store.load(match(store, prompt_after(a)), out, err) && same(a, out), "it reads back queued or written");
        store.flush();
        check(files_in(dir.path) == 4, "its file and three blocks are written");
    }
    ConversationStore store;
    check(store.open(dir.path.string(), 42, kNoCap, err), "the store opens again");
    SavedConversation out;
    const auto m = match(store, prompt_after(a));
    check(m.tokens == (int64_t) a.live.ids.size(), "the whole conversation matches");
    check(store.load(m, out, err) && same(a, out), "it reads back after a restart");
}

// a buffer with bytes past its cells: the file has no place for them, so the conversation is not written
void bytes_past_the_cells() {
    TempDir dir;
    std::string err;
    for (int which : {0, 1}) {
        SavedConversation a = image(1, kBlockCells + 100);
        ConversationBuffer& over = which ? a.kv[0].pooled : a.kv[0].k;
        over.resize_for_overwrite(over.size() + 1);
        over.visit(0, over.size(), [](uint8_t* p, size_t c, size_t) { std::memset(p, 7, c); return true; });
        const std::vector<int32_t> prompt = prompt_after(a);
        ConversationStore store;
        check(store.open(dir.path.string(), 42, kNoCap, err), "a store opens");
        store.put(std::move(a), kNoCap);
        store.flush();
        SavedConversation out;
        check(files_in(dir.path) == 0 && !store.load(match(store, prompt), out, err),
              which ? "pooled bytes with no rows: nothing is written" : "a byte past the cells: nothing is written");
    }
}

// the conversation a match named has gone and another one stands in its place
void match_of_a_gone_conversation() {
    TempDir dir;
    std::string err;
    ConversationStore store;
    check(store.open(dir.path.string(), 42, kNoCap, err), "a store opens");
    const int64_t n = kBlockCells + 10;
    const SavedConversation a = image(1, n), b = image(2, n);
    store.put(image(1, n), kNoCap);
    store.put(image(2, n), kNoCap);
    store.flush();
    const auto m = match(store, prompt_after(a));
    store.put(image(1, n), kNoCap);   // written again: the entry matched above is replaced
    store.flush();
    SavedConversation out;
    check(!store.load(m, out, err), "a match does not read the conversation that took its place");
    check(store.stats().files == 2, "and drops none");
    check(store.load(match(store, prompt_after(a)), out, err) && same(a, out), "the first one reads back by a new match");
    check(store.load(match(store, prompt_after(b)), out, err) && same(b, out), "so does the other one");
}

// What the writer evicts while a conversation is read stays readable for that read.
void reads_beside_evictions() {
    TempDir dir;
    std::string err;
    ConversationStore store;
    const int64_t n = 8 * kBlockCells + 10;
    const SavedConversation a = image(1, n);
    const uint64_t one = 2 * (uint64_t) (n * kCellBytes);
    check(store.open(dir.path.string(), 42, one * 3 / 2, err), "a store with room for one conversation opens");
    bool all = true;
    for (int round = 0; round < 40; ++round) {
        store.put(image(1, n), kNoCap);
        store.flush();
        for (int other = 2; other < 6; ++other) store.put(image(other, n), kNoCap);
        for (int read = 0; read < 4; ++read) {
            const auto m = match(store, prompt_after(a));
            if (m.tokens == 0) break;   // evicted before this read
            SavedConversation out;
            if (!store.load(m, out, err)) {
                if (err == "conversation store: no such entry") break;   // evicted between the two calls
                std::printf("    round %d: %s\n", round, err.c_str());
                all = false;
            } else {
                all = all && same(a, out);
            }
        }
        store.flush();
    }
    check(all, "a read that has begun finds its files whatever the writer evicts");
}

// A block that two conversations share is damaged and one of them finds out: written again for that one, the block counts
// both, so it stays while either is there.
void shared_block_written_again() {
    TempDir dir;
    std::string err;
    ConversationStore store;
    store.open(dir.path.string(), 42, kNoCap, err);
    const int64_t n = kBlockCells + 100;
    const auto forked = [&](int32_t last) {
        SavedConversation s = image(1, n);
        s.live.ids.back() = last;
        return s;
    };
    const SavedConversation a = forked(-10), b = forked(-20);
    store.put(forked(-20), kNoCap);
    store.flush();
    const fs::path file_b = conversation_file(dir.path);
    const auto m = match(store, prompt_after(b));
    store.put(forked(-10), kNoCap);
    store.flush();
    check(files_in(dir.path) == 3, "two conversations share a block");
    fs::path block;
    for (const auto& f : fs::directory_iterator(dir.path))
        if (f.path().filename().string().size() == 38) block = f.path();
    fs::resize_file(block, fs::file_size(block) - 1);
    SavedConversation out;
    check(!store.load(match(store, prompt_after(a)), out, err) && !fs::exists(block), "a damaged block is refused and removed");
    store.put(forked(-10), kNoCap);
    store.flush();
    check(store.load(match(store, prompt_after(a)), out, err) && same(a, out), "written again, it reads back");
    check(store.load(m, out, err) && same(b, out), "for the other conversation too");
    fs::resize_file(file_b, 100);
    check(!store.load(m, out, err), "the other conversation goes, by damage to its own file");
    store.put(image(3, 300), kNoCap);   // the writer collects what no conversation uses
    store.flush();
    check(store.load(match(store, prompt_after(a)), out, err) && same(a, out), "the block stays for the first one");
}

// A conversation edited from some token on serves another reading of its tokens only up to there, from the disk too, and
// shares the blocks that end before it.
void edited_from_a_token_on() {
    TempDir dir;
    std::string err;
    const int64_t n = 3 * kBlockCells + 100, from = 2 * kBlockCells + 50;
    const auto read = [&](int64_t edit_from) {
        SavedConversation s = image(1, n);
        ConversationCheckpoint c;
        c.ids.assign(s.live.ids.begin(), s.live.ids.begin() + from);
        c.state_a.assign(1000, 9);
        s.checkpoints.push_back(std::move(c));
        s.edit_from = edit_from;
        return s;
    };
    {
        ConversationStore store;
        store.open(dir.path.string(), 42, kNoCap, err);
        store.put(read(from), kNoCap);
        store.flush();
    }
    ConversationStore store;
    store.open(dir.path.string(), 42, kNoCap, err);
    const std::vector<int32_t> prompt = prompt_after(image(1, n));
    check(match(store, prompt, from).tokens == n, "edited from the same token on: all of it serves");
    check(match(store, prompt).tokens == from, "without the edit: what comes before it");
    check(match(store, prompt, from + 1).tokens == from, "edited from a later token on: the same");
    check(match(store, prompt, from - 1).tokens == 0, "edited from an earlier token on: nothing");
    check(store.holds(prompt_after(image(1, n)), {}, from) == false && store.holds(image(1, n).live.ids, {}, from) &&
              !store.holds(image(1, n).live.ids, {}, -1), "a stored conversation is one reading of its tokens");
    SavedConversation out;
    check(store.load(match(store, prompt), out, err) && (int64_t) out.live.ids.size() == from && out.edit_from == -1,
          "read back up to there, it holds no edited token");
    check(store.load(match(store, prompt, from), out, err) && out.edit_from == from, "read back whole, it keeps the edit's start");
    const auto blocks = [&] {
        size_t b = 0;
        for (const auto& f : fs::directory_iterator(dir.path)) {   // `<16 hex>-b<16 hex>.bcs`
            const std::string name = f.path().filename().string();
            b += name.size() == 38 && name[17] == 'b' ? 1 : 0;
        }
        return b;
    };
    const size_t before = blocks();
    SavedConversation other = read(-1);
    other.live.ids.back() = -7;
    other.checkpoints.clear();
    store.put(std::move(other), kNoCap);
    store.flush();
    check(before == 3 && blocks() == 4, "the two readings share the blocks before the edit and no other");
}

template <class T>
void patch(std::vector<uint8_t>& bytes, size_t at, T v) { std::memcpy(bytes.data() + at, &v, sizeof v); }

// `change(header block)` applied to the conversation's file, its header hash made to fit
template <class F>
void damaged(const char* what, F change) {
    TempDir dir;
    std::string err;
    const int64_t n = 2 * kBlockCells + 10;
    {
        ConversationStore store;
        store.open(dir.path.string(), 42, kNoCap, err);
        store.put(image(1, n), kNoCap);
        store.flush();
    }
    const fs::path file = conversation_file(dir.path);
    std::vector<uint8_t> h(kHeaderBytes);
    {
        std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
        f.read((char*) h.data(), (std::streamsize) h.size());
        change(h);
        patch(h, kHeaderBytes - 8, (uint64_t) 0);
        patch(h, kHeaderBytes - 8, conversation_store_hash(h.data(), h.size(), 7));
        f.seekp(0);
        f.write((const char*) h.data(), (std::streamsize) h.size());
    }
    ConversationStore store;
    check(store.open(dir.path.string(), 42, kNoCap, err) && store.stats().files == 0 && store.stats().dropped == 1, what);
}

// `change(record)` applied to the conversation's section of `kind`, the hashes over it made to fit: a match is still
// found, its size is no nonsense, and its load is refused.
template <class F>
void damaged_section(const char* what, uint32_t kind, F change) {
    TempDir dir;
    std::string err;
    const SavedConversation a = image(1, 2 * kBlockCells + 10);
    {
        ConversationStore store;
        store.open(dir.path.string(), 42, kNoCap, err);
        store.put(image(1, 2 * kBlockCells + 10), kNoCap);
        store.flush();
    }
    int changed = 0;
    {
        std::fstream f(conversation_file(dir.path), std::ios::in | std::ios::out | std::ios::binary);
        std::vector<uint8_t> h(kHeaderBytes);
        f.read((char*) h.data(), (std::streamsize) h.size());
        uint32_t sections = 0;
        std::memcpy(&sections, h.data() + kSectionsAt, 4);
        std::vector<uint8_t> table(sections * kSectionBytes);
        f.seekg(kTableAt);
        f.read((char*) table.data(), (std::streamsize) table.size());
        for (size_t at = 0; at < table.size(); at += kSectionBytes) {
            uint32_t k = 0;
            std::memcpy(&k, table.data() + at, 4);
            if (k == kind) change(table, at), ++changed;
        }
        patch(h, kTableHashAt, conversation_store_hash(table.data(), table.size(), 11));
        patch(h, kHeaderBytes - 8, (uint64_t) 0);
        patch(h, kHeaderBytes - 8, conversation_store_hash(h.data(), h.size(), 7));
        f.seekp(0);
        f.write((const char*) h.data(), (std::streamsize) h.size());
        f.seekp(kTableAt);
        f.write((const char*) table.data(), (std::streamsize) table.size());
    }
    ConversationStore store;
    SavedConversation out;
    const bool open = store.open(dir.path.string(), 42, kNoCap, err) && store.stats().files == 1;
    const ConversationStore::Match m = match(store, prompt_after(a));
    check(changed > 0 && open && store.load_bytes(m) < (uint64_t) 1 << 30 && !store.load(m, out, err), what);
    if (!err.empty()) std::printf("    (%s)\n", err.c_str());
}
// a branch of a stored conversation counts what it adds, queued as written: nothing is evicted for blocks it shares
void queued_branch() {
    TempDir dir;
    std::string err;
    ConversationStore store;
    constexpr int64_t kBlocks = 16, n = kBlocks * kBlockCells;
    constexpr uint64_t kBytes = (uint64_t) n * kCellBytes * 2;   // a conversation's K/V
    check(store.open(dir.path.string(), 42, 2 * kBytes + kBytes / 2, err), "a store with room for two and a half conversations opens");
    check(store.put(image(1, n), kNoCap) && store.put(image(2, n), kNoCap), "two conversations are queued");
    store.flush();
    SavedConversation small = image(3, 100), branch = image(2, n);   // the branch: another last block of the second
    for (int64_t i = n - 100; i < n; ++i) branch.live.ids[(size_t) i] += 1;
    check(store.put(std::move(small), kNoCap) && store.put(std::move(branch), kNoCap), "a small one and a branch wait together");
    store.flush();
    check(store.stats().evicted == 0 && match(store, prompt_after(image(1, n))).tokens == n, "the first conversation is still there");
}

// a model file rewritten between the samples of its bytes is another file
void file_identity() {
    TempDir dir;
    const fs::path file = dir.path / "pack";
    std::string bytes(4 << 20, 'a');
    std::ofstream(file, std::ios::binary) << bytes;
    const uint64_t before = conversation_store_hash_file(file.string(), 1);
    check(conversation_store_hash_file(file.string(), 1) == before, "a file left alone keeps its identity");
    const auto written = fs::last_write_time(file);
    bytes.replace(100 << 10, 4096, 4096, 'b');
    std::ofstream(file, std::ios::binary) << bytes;
    fs::last_write_time(file, written + std::chrono::seconds(1));
    check(conversation_store_hash_file(file.string(), 1) != before, "one rewritten in part does not");
}
}  // namespace

int main() {
    round_trip();
    queued_branch();
    file_identity();
    bytes_past_the_cells();
    match_of_a_gone_conversation();
    reads_beside_evictions();
    shared_block_written_again();
    edited_from_a_token_on();
    damaged("a file of the format before this one: the file is dropped",
            [](auto& h) { patch(h, kVersionAt, kConversationFormat - 1); });
    damaged("blocks that reach past the tokens: the file is dropped",
            [](auto& h) { patch(h, kBlockCellsAt, 2 * kBlockCells); });
    damaged("blocks whose cells wrap: the file is dropped",
            [](auto& h) { patch(h, kBlockCellsAt, (int64_t) 1 << 62); });
    damaged("more pictures than the file has bytes for: the file is dropped",
            [](auto& h) { patch(h, kImagesAt, (int64_t) 1 << 60); });
    damaged_section("a state stored twice: the load is refused", kStateB,
                    [](auto& t, size_t at) { patch(t, at, kStateA); });
    damaged_section("a layer whose cells and bytes multiply past 64 bits: the load is refused", kKvRates,
                    [](auto& t, size_t at) { patch(t, at + kMetaAt, (int64_t) 1 << 62); });
    damaged_section("a negative rate: the load is refused", kKvRates,
                    [](auto& t, size_t at) { patch(t, at + kMetaAt, (int64_t) -1); });
    damaged_section("a page of more cells than 64 bits count: the load is refused", kKvShape,
                    [](auto& t, size_t at) { patch(t, at + kMetaAt + 4 * 8, ~(uint64_t) 0 >> 1); });
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
