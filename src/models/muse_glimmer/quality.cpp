// Muse Glimmer's quality against a base of llama.cpp's (docs/precision/muse_glimmer.md):
//   muse_glimmer_quality PACK BASE.kld ROWS.f32 [--gpu 0,1] [--window 16] [--wrong 0] [--prompt 2048] [--chunks N]
// BASE is what llama-perplexity --kl-divergence-base writes: texts of n_ctx tokens and the log probabilities after each token
// of their second halves. The first half of a text runs as prompts of at most --prompt rows, the rest through the decode path
// in windows of --window rows, each with --wrong more rows of other tokens that the next window drops. ROWS.f32: per scored row
// the next token's NLL, its NLL in the base, KL(base || pack) in nats and whether the likeliest token is the base's, each as
// llama-perplexity computes it. A row's bits do not depend on the windows, only on how the first half was cut into prompts:
// the attention adds a prompt's positions in an order that goes with its rows.
#include "granite/core/loader.hpp"
#include "granite/log.hpp"
#include "granite/platform/mapped_file.hpp"
#include "models/muse_glimmer/model.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

using namespace granite;
using namespace granite::models::muse_glimmer;

namespace {

[[noreturn]] void die(const std::string& s) {
    log::error("granite quality", "%s", s.c_str());
    std::exit(1);
}
void need(const model::Result& r) {
    if (!r.ok()) die(r.message);
}

struct Row { float nll, base_nll, kl, same; };

// A stored row: a scale and the least log probability as fp32, then a 16-bit step a token.
constexpr int kVocab = 202048;
constexpr int32_t kBos = 200000;
constexpr size_t kStored = kVocab + 4;
Row score(const float* logits, const uint16_t* base, int32_t next) {
    float scale, least;
    std::memcpy(&scale, base, 4);
    std::memcpy(&least, base + 2, 4);
    base += 4;
    const float* const top = std::max_element(logits, logits + kVocab);
    double sum = 0, kl = 0;
    for (int v = 0; v < kVocab; ++v) sum += std::exp(logits[v] - *top);
    const float norm = *top + (float) std::log(sum);
    int best = 0;
    for (int v = 0; v < kVocab; ++v) {
        if (base[v] > base[best]) best = v;
        if (const float lp = scale * base[v] + least; lp > -16.0f) kl += std::exp(lp) * (lp - logits[v] + norm);
    }
    return {norm - logits[next], -(scale * base[next] + least), (float) kl, top - logits == best ? 1.0f : 0.0f};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc % 2) die("usage: muse_glimmer_quality PACK BASE.kld ROWS.f32 [--gpu A,B] [--window N] [--wrong N] [--prompt N] [--chunks N]");
    int gpu[2] = {0, 1}, window = kRows, wrong = 0, prompt = kChunk, most = 1 << 30;
    for (int i = 4; i < argc; i += 2) {
        const std::string flag = argv[i], value = argv[i + 1];
        if (flag == "--window") window = std::clamp(std::atoi(value.c_str()), 1, kRows);
        else if (flag == "--wrong") wrong = std::clamp(std::atoi(value.c_str()), 0, kRows - 1);
        else if (flag == "--prompt") prompt = std::max(std::atoi(value.c_str()), 1);
        else if (flag == "--chunks") most = std::atoi(value.c_str());
        else if (flag != "--gpu" || std::sscanf(value.c_str(), "%d,%d", gpu, gpu + 1) != 2) die("unknown argument: " + flag + " " + value);
    }
    window = std::min(window, kRows - wrong);
    std::string err;
    const auto file = platform::MappedFile::open_ro(argv[2], &err);
    if (!file) die(err);
    int32_t head[3];   // n_ctx, n_vocab, texts
    if (file->size() < 20 || std::memcmp(file->data(), "_logits_", 8)) die(std::string(argv[2]) + ": not a base of llama-perplexity");
    std::memcpy(head, file->data() + 8, sizeof head);
    const int ctx = head[0], texts = std::min(head[2], most), first = ctx / 2, rows_each = ctx - 1 - first;
    if (head[1] != kVocab || ctx < 4 || texts < 1 || file->size() != 20 + (size_t) head[2] * (ctx * 4ull + rows_each * kStored * 2)) die(std::string(argv[2]) + ": its size is not that of its header");
    std::vector<int32_t> tokens((size_t) head[2] * ctx);
    std::memcpy(tokens.data(), file->data() + 20, tokens.size() * 4);
    // llama-perplexity reads every text with BOS in place of its first token, and writes the text's own token to the base.
    for (int c = 0; c < head[2]; ++c) tokens[(size_t) c * ctx] = kBos;
    const uint8_t* const stored = file->data() + 20 + tokens.size() * 4;

    if (cudaSetDevice(gpu[0])) die("no such card");
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.peer_devices = {gpu[1]};
    req.max_context = ctx + kRows;
    core::Loader loader;
    core::LoadPlan reads;
    MuseModel model{EditOptions{}};   // outlives its sessions
    std::vector<std::unique_ptr<model::ModelSession>> sessions;
    if (!loader.prepare({-1}, err)) die(err);
    need(model.plan(req, reads, sessions));
    if (model.pack_.geo.n_vocab != kVocab) die(std::string(argv[1]) + ": its vocabulary is not Muse Glimmer 1.5's");
    if (!core::place_start(loader, reads, err)) die(err);
    need(model.attach(req, sessions));
    model::ModelSession& session = *sessions[0];

    std::vector<Row> out((size_t) texts * rows_each);
    std::vector<float> logits((size_t) rows_each * kVocab);
    for (int c = 0; c < texts; ++c) {
        const int32_t* const ids = tokens.data() + (size_t) c * ctx;
        for (int at = 0; at < first; at += prompt) {
            model::PrefillRequest p;
            p.tokens = ids + at;
            p.n_tokens = std::min(prompt, first - at);
            p.pos = at;
            need(session.prefill_chunk(p));
        }
        for (int r = 0; r < rows_each; r += window) {
            int32_t rows[kRows], picks[kRows];
            const int n = std::min(window, rows_each - r);
            std::copy_n(ids + first + r, n, rows);
            for (int k = 0; k < wrong; ++k) rows[n + k] = (rows[k % n] + 7919 * (k + 1)) % kVocab;
            model::DecodeRequest d;
            d.tokens = rows;
            d.n_tokens = n + wrong;
            d.pos = first + r;
            d.row_tokens = picks;
            need(session.decode_window(d));
            for (int k = 0; k < n; ++k) need(session.copy_logits(k, logits.data() + (size_t) (r + k) * kVocab));
        }
        std::atomic<int> next{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < 16; ++t)
            pool.emplace_back([&] {
                std::vector<uint16_t> base(kStored);
                for (int r; (r = next++) < rows_each;) {
                    std::memcpy(base.data(), stored + ((size_t) c * rows_each + r) * kStored * 2, kStored * 2);
                    out[(size_t) c * rows_each + r] = score(logits.data() + (size_t) r * kVocab, base.data(), ids[first + r + 1]);
                }
            });
        for (auto& t : pool) t.join();
        double kl = 0;
        for (int r = 0; r < rows_each; ++r) kl += out[(size_t) c * rows_each + r].kl;
        std::printf("text %d: KL %.5f\n", c, kl / rows_each);
        std::fflush(stdout);
    }
    std::FILE* f = std::fopen(argv[3], "wb");
    if (!f || std::fwrite(out.data(), sizeof(Row), out.size(), f) != out.size() || std::fclose(f)) die(std::string("cannot write ") + argv[3]);
    double kl = 0, same = 0;
    for (const Row& r : out) kl += r.kl, same += r.same;
    std::printf("%zu rows of %d texts: KL %.5f, same top-1 %.2f%%\n", out.size(), texts, kl / out.size(), 100 * same / out.size());
    return 0;
}
