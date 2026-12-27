// The Nano's quality against stored log probabilities of the release (docs/precision/mistral5.md):
//   mistral5_quality PACK REFERENCE.safetensors ROWS.tsv [--kv fp8] [--max-context 34816] [--gpu 0,1] [--conversations 0,5,9]
// The reference's row i holds the likeliest tokens after tokens 0..i of its conversation, their log probabilities and the
// mass left over. Stored rows run through the decode path in windows, the tokens between them as prompt chunks. ROWS.tsv:
// conversation, position, KL(reference || pack) in nats with the left-over mass as one outcome, the next token's NLL, and
// whether the likeliest token is the reference's. tools/quality_rows.py summarizes and compares such files.
#include "granite/core/loader.hpp"
#include "granite/core/model_file.hpp"
#include "granite/log.hpp"
#include "granite/platform/mapped_file.hpp"
#include "models/mistral5/model.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

using namespace granite;
using namespace granite::models::mistral5;

namespace {
[[noreturn]] void die(const std::string& s) {
    log::error("granite quality", "%s", s.c_str());
    std::exit(1);
}
void need(const model::Result& r) { if (!r.ok()) die(r.message); }

struct Reference {
    platform::MappedFile file;
    const int64_t *conv, *row;
    const int32_t *tokens, *ids;
    const float *lp, *left;
    int64_t n_conv, n_tokens;

    explicit Reference(const std::string& path) {
        std::string err;
        auto view = platform::MappedFile::open_ro(path, &err);
        if (!view) die(err);
        file = std::move(*view);
        const auto* p = file.data();
        uint64_t head = 0;
        if (file.size() >= 8) std::memcpy(&head, p, 8);
        core::Json j;
        if (file.size() < 8 || head > file.size() - 8 || !core::parse_json((const char*) p + 8, head, j, err)) die(path + ": not safetensors");
        const uint64_t base = 8 + head;
        auto at = [&](const char* name, const char* type, size_t width, int64_t& n) -> const void* {
            const core::Json* t = j.get(name);
            const core::Json *d = t ? t->get("dtype") : nullptr, *o = t ? t->get("data_offsets") : nullptr;
            if (!d || d->s != type || !o || o->items.size() != 2 || o->items[1].u64() > file.size() - base || o->items[0].u64() > o->items[1].u64() ||
                (o->items[1].u64() - o->items[0].u64()) % width)
                die(path + ": no " + name + " of type " + type);
            n = (int64_t) ((o->items[1].u64() - o->items[0].u64()) / width);
            return p + base + o->items[0].u64();
        };
        int64_t n_row, n_ids, n_lp, n_left;
        conv = (const int64_t*) at("conv_off", "I64", 8, n_conv);
        row = (const int64_t*) at("row_off", "I64", 8, n_row);
        tokens = (const int32_t*) at("tokens", "I32", 4, n_tokens);
        ids = (const int32_t*) at("topk_ids", "I32", 4, n_ids);
        lp = (const float*) at("topk_lp", "F32", 4, n_lp);
        left = (const float*) at("leftover", "F32", 4, n_left);
        if (--n_conv < 1 || n_row != n_tokens + 1 || n_ids != n_lp || n_left != n_tokens || conv[0] || conv[n_conv] != n_tokens ||
            row[0] || row[n_tokens] != n_ids || !std::is_sorted(conv, conv + n_conv + 1) || !std::is_sorted(row, row + n_tokens + 1))
            die(path + ": the arrays disagree");
    }
    /// Every token below the vocabulary's size.
    void check(int n_vocab) const {
        auto inside = [n_vocab](int32_t t) { return t >= 0 && t < n_vocab; };
        if (!std::all_of(tokens, tokens + n_tokens, inside) || !std::all_of(ids, ids + row[n_tokens], inside)) die("the reference holds tokens outside the vocabulary");
    }
    bool stored(int64_t i) const { return row[i + 1] > row[i]; }
};

struct Row { int conv; int64_t pos; double kl, nll; bool same; };

void score(const Reference& ref, int64_t i, const float* logits, int n_vocab, Row& r) {
    const float* top = std::max_element(logits, logits + n_vocab);
    double sum = 0, kl = 0, mass = 0;
    for (int v = 0; v < n_vocab; ++v) sum += std::exp(logits[v] - *top);
    const double norm = *top + std::log(sum);
    for (int64_t k = ref.row[i]; k < ref.row[i + 1]; ++k) {
        const double lq = logits[ref.ids[k]] - norm;
        kl += std::exp((double) ref.lp[k]) * (ref.lp[k] - lq);
        mass += std::exp(lq);
    }
    if (const double rest = ref.left[i]; rest > 0) kl += rest * (std::log(rest) - std::log(std::max(1 - mass, 1e-10)));
    r.kl = kl;
    r.nll = norm - logits[ref.tokens[i + 1]];
    r.same = top - logits == ref.ids[ref.row[i]];
}

// Scores rows on host threads while the cards go on: a row waits for a free buffer.
class Scorer {
public:
    Scorer(const Reference& ref, int n_vocab, std::vector<Row>& rows) : ref_(ref), V_(n_vocab), rows_(rows), buffers_((size_t) kBuffers * n_vocab) {
        for (int i = 0; i < kBuffers; ++i) idle_.push_back(i);
        for (int t = 0; t < 8; ++t) pool_.emplace_back([this] { work(); });
    }
    ~Scorer() {
        { std::lock_guard<std::mutex> lk(mu_); end_ = true; }
        job_.notify_all();
        for (auto& t : pool_) t.join();
    }
    float* buffer(int& slot) {
        std::unique_lock<std::mutex> lk(mu_);
        free_.wait(lk, [&] { return !idle_.empty(); });
        slot = idle_.back();
        idle_.pop_back();
        return buffers_.data() + (size_t) slot * V_;
    }
    void add(int slot, int64_t i, size_t out) {
        { std::lock_guard<std::mutex> lk(mu_); jobs_.push_back({slot, i, out}); }
        job_.notify_one();
    }

private:
    static constexpr int kBuffers = 64;
    struct Job { int slot; int64_t i; size_t out; };
    void work() {
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            job_.wait(lk, [&] { return end_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            const Job j = jobs_.front();
            jobs_.pop_front();
            lk.unlock();
            score(ref_, j.i, buffers_.data() + (size_t) j.slot * V_, V_, rows_[j.out]);
            lk.lock();
            idle_.push_back(j.slot);
            lk.unlock();
            free_.notify_one();
        }
    }
    const Reference& ref_;
    int V_;
    std::vector<Row>& rows_;
    std::vector<float> buffers_;
    std::mutex mu_;
    std::condition_variable job_, free_;
    std::deque<Job> jobs_;
    std::vector<int> idle_;
    bool end_ = false;
    std::vector<std::thread> pool_;
};
}

int main(int argc, char** argv) {
    if (argc < 4 || argc % 2) die("usage: mistral5_quality PACK REFERENCE.safetensors ROWS.tsv [--kv F] [--max-context N] [--gpu A,B] [--conversations LIST]");
    std::string kv = "fp8", list;
    long long context = 34816;
    int gpu[2] = {0, 1};
    for (int i = 4; i < argc; i += 2) {
        const std::string flag = argv[i], value = argv[i + 1];
        if (flag == "--kv" && (value == "fp8" || value == "int8" || value == "basinkv")) kv = value;
        else if (flag == "--max-context") context = std::stoll(value);
        else if (flag == "--conversations") list = value;
        else if (flag != "--gpu" || std::sscanf(value.c_str(), "%d,%d", gpu, gpu + 1) != 2) die("unknown argument: " + flag + " " + value);
    }
    const Reference ref(argv[2]);
    std::vector<int> chosen;
    std::istringstream in(list);
    for (std::string c; std::getline(in, c, ',');) chosen.push_back(std::stoi(c));
    if (list.empty()) for (int c = 0; c < ref.n_conv; ++c) chosen.push_back(c);
    size_t total = 0;
    for (int c : chosen) {
        if (c < 0 || c >= ref.n_conv) die("no conversation " + std::to_string(c));
        for (int64_t i = ref.conv[c]; i < ref.conv[c + 1] - 1; ++i) total += ref.stored(i);
    }

    if (!total) die("the reference stores no row of these conversations");

    if (cudaSetDevice(gpu[0])) die("no such card");
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.peer_devices = {gpu[1]};
    req.max_context = context;
    req.kv = kv;
    req.vram_reserve_mib = 256;
    core::Loader loader;
    core::LoadPlan reads;
    std::string err;
    std::vector<std::unique_ptr<model::ModelSession>> sessions;
    Mistral5Model model(true, EditOptions{});
    if (!loader.prepare({-1}, err)) die(err);
    need(model.plan(req, reads, sessions));
    if (!core::place_start(loader, reads, err)) die(err);
    need(model.attach(req, sessions));
    ref.check((int) model.desc().n_vocab);
    model::ModelSession& session = *sessions[0];

    std::vector<Row> rows(total);
    {
        Scorer scorer(ref, (int) model.desc().n_vocab, rows);
        size_t out = 0;
        for (int c : chosen) {
            const int64_t first = ref.conv[c], last = ref.conv[c + 1] - 1;   // nothing follows the last token
            for (int64_t a = first, b; a < last; a = b) {
                const bool stored = ref.stored(a);
                for (b = a; b < last && ref.stored(b) == stored && (!stored || b - a < kRows); ++b) {}
                if (!stored) {
                    model::PrefillRequest p;
                    p.tokens = ref.tokens + a;
                    p.n_tokens = (int) (b - a);
                    p.pos = a - first;
                    need(session.prefill_chunk(p));
                    continue;
                }
                int32_t picks[kRows];
                model::DecodeRequest d;
                d.tokens = ref.tokens + a;
                d.n_tokens = (int) (b - a);
                d.pos = a - first;
                d.row_tokens = picks;
                need(session.decode_window(d));
                for (int k = 0; k < (int) (b - a); ++k) {
                    int slot;
                    need(session.copy_logits(k, scorer.buffer(slot)));
                    rows[out].conv = c;
                    rows[out].pos = a + k - first;
                    scorer.add(slot, a + k, out++);
                }
            }
        }
    }
    std::FILE* f = std::fopen(argv[3], "w");
    if (!f) die(std::string("cannot write ") + argv[3]);
    double kl = 0, same = 0;
    for (const Row& r : rows) {
        std::fprintf(f, "%d\t%lld\t%.7g\t%.7g\t%d\n", r.conv, (long long) r.pos, r.kl, r.nll, r.same);
        kl += r.kl;
        same += r.same;
    }
    if (std::fclose(f)) die(std::string("writing ") + argv[3]);
    std::printf("%zu rows of %zu conversations: KL %.5f, same top-1 %.2f%%\n", rows.size(), chosen.size(), kl / total, 100 * same / total);
    return 0;
}
