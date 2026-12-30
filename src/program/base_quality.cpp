// src/program/base_quality.cpp - see include/granite/program/base_quality.hpp.
#include "granite/program/base_quality.hpp"

#include "granite/core/loader.hpp"
#include "granite/log.hpp"
#include "granite/platform/mapped_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace granite::program {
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
Row score(const float* logits, const uint16_t* base, int32_t next, int vocab) {
    float scale, least;
    std::memcpy(&scale, base, 4);
    std::memcpy(&least, base + 2, 4);
    base += 4;
    const float* const top = std::max_element(logits, logits + vocab);
    double sum = 0, kl = 0;
    for (int v = 0; v < vocab; ++v) sum += std::exp(logits[v] - *top);
    const float norm = *top + (float) std::log(sum);
    int best = 0;
    for (int v = 0; v < vocab; ++v) {
        if (base[v] > base[best]) best = v;
        if (const float lp = scale * base[v] + least; lp > -16.0f) kl += std::exp(lp) * (lp - logits[v] + norm);
    }
    return {norm - logits[next], -(scale * base[next] + least), (float) kl, top - logits == best ? 1.0f : 0.0f};
}

}  // namespace

int base_quality(int argc, char** argv, const BaseQuality& spec, model::LoadedModel& model) {
    if (argc < 4 || argc % 2)
        die(std::string("usage: ") + spec.tool + " PACK BASE.kld ROWS.f32" + (spec.engram ? " --engram FILE" : "") +
            " [--gpu A,B] [--window N] [--wrong N] [--prompt N] [--chunks N]");
    int gpu[2] = {0, 1}, window = spec.rows, wrong = 0, prompt = spec.prompt, most = 1 << 30;
    std::string engram;
    for (int i = 4; i < argc; i += 2) {
        const std::string flag = argv[i], value = argv[i + 1];
        if (flag == "--engram" && spec.engram) engram = value;
        else if (flag == "--window") window = std::clamp(std::atoi(value.c_str()), 1, spec.rows);
        else if (flag == "--wrong") wrong = std::clamp(std::atoi(value.c_str()), 0, spec.rows - 1);
        else if (flag == "--prompt") prompt = std::max(std::atoi(value.c_str()), 1);
        else if (flag == "--chunks") most = std::atoi(value.c_str());
        else if (flag != "--gpu" || std::sscanf(value.c_str(), "%d,%d", gpu, gpu + 1) != 2) die("unknown argument: " + flag + " " + value);
    }
    window = std::min(window, spec.rows - wrong);
    std::string err;
    const size_t row_words = (size_t) spec.vocab + 4;   // of a stored row
    const auto file = platform::MappedFile::open_ro(argv[2], &err);
    if (!file) die(err);
    int32_t head[3];   // n_ctx, n_vocab, texts
    if (file->size() < 20 || std::memcmp(file->data(), "_logits_", 8)) die(std::string(argv[2]) + ": not a base of llama-perplexity");
    std::memcpy(head, file->data() + 8, sizeof head);
    const int ctx = head[0], texts = std::min(head[2], most), first = ctx / 2, rows_each = ctx - 1 - first;
    if (head[1] != spec.vocab || ctx < 4 || texts < 1 || file->size() != 20 + (size_t) head[2] * (ctx * 4ull + rows_each * row_words * 2))
        die(std::string(argv[2]) + ": its size is not that of its header");
    std::vector<int32_t> tokens((size_t) head[2] * ctx);
    std::memcpy(tokens.data(), file->data() + 20, tokens.size() * 4);
    const uint8_t* const stored = file->data() + 20 + tokens.size() * 4;
    // llama-perplexity reads every text with BOS in place of its first token, when the model has one, and writes the text's own
    // token to the base.
    if (spec.bos >= 0)
        for (int c = 0; c < head[2]; ++c) tokens[(size_t) c * ctx] = spec.bos;

    if (cudaSetDevice(gpu[0])) die("no such card");
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.peer_devices = {gpu[1]};
    req.max_context = ctx + spec.rows;
    req.engram = engram;
    core::Loader loader;
    core::LoadPlan reads;
    std::vector<std::unique_ptr<model::ModelSession>> sessions;
    if (!loader.prepare({-1}, err)) die(err);
    need(model.plan(req, reads, sessions));
    if (model.desc().n_vocab != spec.vocab)
        die(std::string(argv[1]) + ": its vocabulary is not the " + std::to_string(spec.vocab) + " tokens of this model");
    if (!core::place_start(loader, reads, err)) die(err);
    need(model.attach(req, sessions));
    model::ModelSession& session = *sessions[0];

    std::vector<Row> out((size_t) texts * rows_each);
    std::vector<float> logits((size_t) rows_each * spec.vocab);
    std::vector<int32_t> rows((size_t) spec.rows), picks((size_t) spec.rows);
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
            const int n = std::min(window, rows_each - r);
            std::copy_n(ids + first + r, n, rows.begin());
            for (int k = 0; k < wrong; ++k) rows[(size_t) (n + k)] = (rows[(size_t) (k % n)] + 7919 * (k + 1)) % spec.vocab;
            model::DecodeRequest d;
            d.tokens = rows.data();
            d.n_tokens = n + wrong;
            d.pos = first + r;
            d.row_tokens = picks.data();
            need(session.decode_window(d));
            for (int k = 0; k < n; ++k) need(session.copy_logits(k, logits.data() + (size_t) (r + k) * spec.vocab));
        }
        std::atomic<int> next{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < 16; ++t)
            pool.emplace_back([&] {
                std::vector<uint16_t> base(row_words);
                for (int r; (r = next++) < rows_each;) {
                    std::memcpy(base.data(), stored + ((size_t) c * rows_each + r) * row_words * 2, row_words * 2);
                    out[(size_t) c * rows_each + r] = score(logits.data() + (size_t) r * spec.vocab, base.data(), ids[first + r + 1], spec.vocab);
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

}  // namespace granite::program
