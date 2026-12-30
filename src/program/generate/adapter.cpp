// src/program/generate/adapter.cpp - models served by their adapter session: the CLI path and the --serve line protocol.
#include "run.hpp"
#include "session_model.hpp"
#include "../cli/tokens.hpp"
#include "../serve/session_engine.hpp"

#include "granite/artifact/gguf_reader.hpp"
#include "granite/core/diag.hpp"
#include "granite/core/model_file.hpp"
#include "granite/core/shipped_profiles.hpp"
#include "granite/log.hpp"
#include "granite/model/adapter.hpp"
#include "granite/model/batch_check.hpp"
#include "granite/platform/file.hpp"
#include "granite/platform/process.hpp"
#include "granite/program/options.hpp"
#include "granite/protocol.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iterator>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>

namespace granite::program::generate {

namespace {

using Clock = std::chrono::steady_clock;
namespace cli = granite::program::cli;

// The name of the engine's expert profile for a model (data/profiles/<key>.prof): the adapter's architecture `name` and
// the file's counts.
std::string profile_key(const granite::core::Json& meta, const std::string& name) {
    using T = granite::core::Json::Type;
    const granite::core::Json* kv = meta.get("gguf_kv");
    const granite::core::Json* arch = kv ? kv->get("general.architecture") : nullptr;
    if (arch == nullptr || !arch->is_string() || arch->s.empty()) return {};
    // the counts under the architecture's own prefix, or under the one other prefix a converter wrote them with
    std::string prefix = arch->s;
    if (kv->get(prefix + ".block_count") == nullptr) {
        prefix.clear();
        for (const auto& [name, v] : kv->members) {
            const size_t at = name.size() > 12 ? name.size() - 12 : std::string::npos;
            if (at == std::string::npos || name.compare(at, 12, ".block_count") != 0) continue;
            if (!prefix.empty()) return {};
            prefix = name.substr(0, at);
        }
    }
    const granite::core::Json* nl = kv->get(prefix + ".block_count");
    const granite::core::Json* ne = kv->get(prefix + ".expert_count");
    if (nl == nullptr || ne == nullptr || nl->type != T::Int || ne->type != T::Int || nl->neg || ne->neg) return {};
    return name + "-" + std::to_string(nl->u64()) + "x" + std::to_string(ne->u64());
}

int fatal_start_error(const std::string& text) {
    granite::log::error("granite", "%s", text.c_str());
    return 1;
}

bool g_diag_serial_prompt = false;   // --diag-serial-prompt
std::FILE* g_diag_logits = nullptr;  // --diag-logits FILE: each decoded row's logits (the serial prompt and the last prompt token)
int64_t g_n_vocab = 0;

/// A picture's embedding block, placed before the prompt token at `at`.
struct AdapterImage {
    int64_t at = 0;
    std::vector<float> rows;
    int n_rows = 0;
    granite::model::ImageGrid grid;
};

struct AdapterTimes {
    double prompt_ms = 0;
    int64_t prompt_tokens = 0;   ///< positions in the prompt: text tokens and picture rows
    int64_t reused = 0;          ///< leading positions the session already held
};

/// Runs the prompt (text and picture blocks, in order) through the session and decodes its last token, which must be
/// text. `next` is the token after the prompt; `pos` the next free position. The first `reuse` tokens (no pictures)
/// are already in the session. `report`: print `PP <position> <positions in the prompt> <ms> <tok/s>` as the prompt is
/// read, the reused positions counted as read and left out of the speed.
bool adapter_prompt(granite::model::ModelSession& sess, const std::vector<int32_t>& toks,
                    const std::vector<AdapterImage>& images, int32_t& next, int64_t& pos, AdapterTimes& tm,
                    std::string& err, float* logits = nullptr, size_t reuse = 0, bool report = false) {
    const auto t0 = Clock::now();
    pos = (int64_t) reuse;
    int64_t total = (int64_t) toks.size();
    for (const AdapterImage& im : images) total += im.n_rows;
    // live progress inside a prefill chunk, as PL lines at most twice a second (from the layer ticks' thread)
    auto live_at = [&](int64_t at) {
        static std::atomic<double> last_ms{-1e9};
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        const double prev = last_ms.load();
        if (ms - prev < 500.0 && ms >= prev) return;
        last_ms.store(ms);
        granite::protocol::emit("PL %lld %lld %.0f %.1f\n", (long long) at, (long long) total, ms,
                               ms > 0.0 ? 1000.0 * (double) (at - (int64_t) reuse) / ms : 0.0);
    };
    auto report_at = [&](int64_t at) {
        if (!report) return;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::printf("PP %lld %lld %.0f %.1f\n", (long long) at, (long long) total, ms,
                    ms > 0.0 ? 1000.0 * (double) (at - (int64_t) reuse) / ms : 0.0);
        std::fflush(stdout);
    };
    size_t done = reuse;   // prompt tokens consumed
    const size_t n_pre = toks.size() - 1;
    granite::model::Result r;
    for (size_t i = 0; r.ok() && i <= images.size(); ++i) {
        const size_t end = i < images.size() ? (size_t) images[i].at : n_pre;
        if (end > done) {
            granite::model::PrefillRequest pr;
            pr.tokens = toks.data() + done;
            pr.n_tokens = (int) (end - done);
            pr.pos = pos;
            pr.rows_after = total - 1 - (pos + pr.n_tokens);
            if (g_diag_serial_prompt) {   // one token per step, through the decode path
                for (int t = 0; r.ok() && t < pr.n_tokens; ++t) {
                    int32_t row_next = -1;
                    granite::model::DecodeRequest one;
                    one.tokens = pr.tokens + t;
                    one.n_tokens = 1;
                    one.pos = pos + t;
                    one.next_token = &row_next;
                    std::vector<float> row_logits;
                    if (g_diag_logits) {
                        row_logits.resize((size_t) g_n_vocab);
                        one.logits = row_logits.data();
                    }
                    r = sess.decode_window(one);
                    if (g_diag_logits) std::fwrite(row_logits.data(), sizeof(float), row_logits.size(), g_diag_logits);
                    std::printf("R %lld %d\n", (long long) (pos + t), row_next);
                }
                pos += pr.n_tokens;
                done = end;
                continue;
            }
            const int64_t base = pos;
            if (report) pr.progress = [&, base](int n) { report_at(base + n); };
            if (report) pr.live = [&, base](int n) { live_at(base + n); };
            const auto tp = Clock::now();
            r = sess.prefill_chunk(pr);
            granite::log::info("granite generate", "batched prefill %d tokens in %.0f ms", pr.n_tokens,
                         std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
            pos += pr.n_tokens;
            done = end;
            if (r.ok()) report_at(pos);
        }
        if (r.ok() && i < images.size()) {
            const auto tp = Clock::now();
            r = sess.prefill_embeddings(images[i].rows.data(), images[i].n_rows, pos, images[i].grid);
            granite::log::info("granite generate", "image prefill %d rows in %.0f ms", images[i].n_rows,
                         std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
            pos += images[i].n_rows;
            if (r.ok()) report_at(pos);
        }
    }
    if (r.ok()) {
        granite::model::DecodeRequest dr;
        dr.tokens = toks.data() + n_pre;
        dr.n_tokens = 1;
        dr.pos = pos;
        dr.next_token = &next;
        std::vector<float> diag_row;
        if (g_diag_logits && logits == nullptr) {
            diag_row.resize((size_t) g_n_vocab);
            logits = diag_row.data();
        }
        dr.logits = logits;
        r = sess.decode_window(dr);
        if (g_diag_logits) std::fwrite(logits, sizeof(float), (size_t) g_n_vocab, g_diag_logits);
        ++pos;
    }
    tm.prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    tm.prompt_tokens = pos;
    tm.reused = (int64_t) reuse;
    if (!r.ok()) err = r.message;
    return r.ok();
}

}  // namespace

// The CLI path of a session model: greedy decode of a pre-tokenized prompt, one `T <id>` line per token.
// Each --image's embedding block goes before the prompt token at its --image-at index.
int adapter_generate(granite::model::ModelSession* sess, const std::vector<int64_t>& prompt, int64_t max_new,
                            const std::vector<int64_t>& stop_ids, const std::vector<std::string>& images,
                            const std::vector<int64_t>& image_at) {
    if (images.size() != image_at.size()) {
        granite::log::error("granite generate", "every --image needs an --image-at");
        return 2;
    }
    std::vector<int32_t> toks(prompt.begin(), prompt.end());
    // the pictures, encoded before the prompt runs
    std::vector<AdapterImage> blocks(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        if (image_at[i] < 0 || image_at[i] >= (int64_t) toks.size() || (i > 0 && image_at[i] < image_at[i - 1])) {
            granite::log::error("granite generate", "--image-at must rise and stay inside the prompt");
            return 2;
        }
        blocks[i].at = image_at[i];
        std::ifstream f(images[i], std::ios::binary);
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (bytes.empty()) {
            granite::log::error("granite generate", "cannot read the image %s", images[i].c_str());
            return 1;
        }
        const auto te = Clock::now();
        const granite::model::Result er = sess->encode_image(bytes.data(), bytes.size(), blocks[i].rows, blocks[i].n_rows, blocks[i].grid);
        if (!er.ok()) {
            granite::log::error("granite generate", "%s: %s", images[i].c_str(), er.message.c_str());
            return 1;
        }
        granite::log::info("granite generate", "image %s -> %d rows in %.0f ms", images[i].c_str(), blocks[i].n_rows,
                     std::chrono::duration<double, std::milli>(Clock::now() - te).count());
    }
    if (!images.empty()) sess->images_done();
    int32_t next = -1;
    int64_t pos = 0;
    AdapterTimes tm;
    std::string err;
    const auto t0 = Clock::now();
    if (!adapter_prompt(*sess, toks, blocks, next, pos, tm, err)) {
        granite::log::error("granite generate", "%s", err.c_str());
        return 1;
    }
    const auto t1 = Clock::now();
    // A window holds the last pick and the drafter's drafts after it.
    const int cap = sess->max_window();
    std::vector<int32_t> window((size_t) cap), rows((size_t) cap), drafts((size_t) cap);
    std::vector<float> conf((size_t) cap);
    std::vector<float> diag_rows;
    int64_t made = 0, windows = 0, offered = 0, accepted = 0;
    std::vector<int64_t> offered_at((size_t) cap, 0), accepted_at((size_t) cap, 0);   // by draft position (1 = the first draft)
    double ms_draft = 0, ms_verify = 0;
    bool stop = false;
    const auto emit = [&](int32_t tok) {
        std::printf("T %d\n", tok);
        ++made;
        for (int64_t s : stop_ids) stop = stop || s == tok;
    };
    emit(next);
    std::fflush(stdout);
    while (!stop && made < max_new) {
        const auto w0 = Clock::now();
        int n_draft = 0;
        if (cap > 1) {
            granite::model::Result dres = sess->draft_begin(next, pos, cap - 1);
            if (dres.ok()) dres = sess->draft_end(drafts.data(), conf.data(), cap - 1, n_draft, {});   // a fixed window verifies every draft
            if (dres.ok() && !granite::core::diagnostics().draft_log.empty()) {   // --draft-log: the position, the anchor and the drafts of each window
                if (std::FILE* f = std::fopen(granite::core::diagnostics().draft_log.c_str(), "a")) {
                    std::fprintf(f, "D %lld %d", (long long) pos, next);
                    for (int i = 0; i < n_draft; ++i) std::fprintf(f, " %d/%.3f", drafts[(size_t) i], (double) conf[(size_t) i]);
                    std::fputc('\n', f);
                    std::fclose(f);
                }
            }
            if (!dres.ok() && dres.status != granite::model::Status::NotImplemented) {
                granite::log::error("granite generate", "%s", dres.message.c_str());
                return 1;
            }
        }
        const int T = 1 + n_draft;
        window[0] = next;
        std::copy(drafts.begin(), drafts.begin() + n_draft, window.begin() + 1);
        const auto w1 = Clock::now();
        granite::model::DecodeRequest dr;
        dr.tokens = window.data();
        dr.n_tokens = T;
        dr.pos = pos;
        (T > 1 ? dr.row_tokens : dr.next_token) = rows.data();
        if (g_diag_logits) {
            diag_rows.resize((size_t) cap * (size_t) g_n_vocab);
            dr.logits = diag_rows.data();
        }
        const granite::model::Result r = sess->decode_window(dr);
        if (!r.ok()) {
            granite::log::error("granite generate", "%s", r.message.c_str());
            return 1;
        }
        const auto w2 = Clock::now();
        ms_draft += std::chrono::duration<double, std::milli>(w1 - w0).count();
        ms_verify += std::chrono::duration<double, std::milli>(w2 - w1).count();
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == rows[(size_t) a]) ++a;
        ++windows;
        offered += T - 1;
        accepted += a;
        for (int k = 0; k < T - 1; ++k) {
            ++offered_at[(size_t) k];
            accepted_at[(size_t) k] += k < a;
        }
        if (g_diag_logits) std::fwrite(diag_rows.data(), sizeof(float), (size_t) (a + 1) * (size_t) g_n_vocab, g_diag_logits);
        for (int i = 0; i <= a && !stop && made < max_new; ++i) emit(rows[(size_t) i]);
        std::fflush(stdout);
        pos += a + 1;
        next = rows[(size_t) a];
    }
    const auto t2 = Clock::now();
    granite::log::info("granite generate", "prompt %.0f ms, %lld tokens in %.0f ms",
                 std::chrono::duration<double, std::milli>(t1 - t0).count(), (long long) made,
                 std::chrono::duration<double, std::milli>(t2 - t1).count());
    if (cap > 1) {
        std::string by;
        for (int k = 0; k + 1 < cap && offered_at[(size_t) k] > 0; ++k)
            by += (k ? " " : "") + std::to_string(accepted_at[(size_t) k]) + "/" + std::to_string(offered_at[(size_t) k]);
        granite::log::info("granite generate", "drafts accepted by position: %s", by.c_str());
    }
    if (cap > 1)
        granite::log::info("granite generate", "windows %lld of %.2f tokens: %lld of %lld drafts accepted; draft %.2f ms, verify %.2f ms per window",
                          (long long) windows, windows ? (double) (accepted + windows) / (double) windows : 0.0, (long long) accepted,
                          (long long) offered, windows ? ms_draft / (double) windows : 0.0, windows ? ms_verify / (double) windows : 0.0);
    return 0;
}

int run_session_model(granite::program::CommonOptions& o, const granite::model::ModelAdapter& model_adapter) {
    const granite::model::ModelAdapter* adapter = &model_adapter;
    granite::core::ModelFile model_file;
    {
        std::string merr;
        if (!model_file.open(o.model, merr) || !model_file.load_meta(merr) || !model_file.register_gguf_view(merr))
            return fatal_start_error("--model: " + merr);
    }
    o.native_shards = {o.model};
    g_diag_serial_prompt = o.diag_serial_prompt;
    if (!o.diag_logits.empty()) {
        g_diag_logits = std::fopen(o.diag_logits.c_str(), "wb");
        if (g_diag_logits == nullptr) return fatal_start_error("--diag-logits: cannot write " + o.diag_logits);
    }
    try {
        const granite::GgufFile model_gguf(o.native_shards.front());
        std::string err = adapter->validate(model_gguf);
        if (!err.empty()) return fatal_start_error(err);
        const granite::model::ModelDesc desc = adapter->describe(model_gguf);
        g_n_vocab = desc.n_vocab;
        for (const int64_t id : o.tokens)
            if (id < 0 || id >= g_n_vocab)
                return fatal_start_error("token id " + std::to_string(id) + " is outside the model's vocabulary of " + std::to_string(g_n_vocab));
        granite::model::Started started;
        granite::model::LoadRequest lreq;
        lreq.paths = o.native_shards;
        lreq.diag_dump = o.diag_dump;
        lreq.peer_devices = o.peer_devices;
        lreq.max_context = o.max_context;
        lreq.sessions = std::max(o.batch, 1);
        lreq.vision = o.vision;
        lreq.vision_encoder = o.vision_in_engine;
        lreq.mmproj = o.mmproj;
        lreq.expert_profile = o.expert_profile;
        const std::string key = profile_key(model_file.meta(), adapter->arch());
        {   // what the engine ships for this pack must be there; --expert-profile stands in for the main one
            std::vector<std::string> need;
            for (const std::string& name : adapter->shipped_profiles(key)) {
                if (!(name == key + ".prof" && !o.expert_profile.empty())) need.push_back(name);
            }
            const std::string miss = granite::core::missing_shipped_profile(granite::platform::install_root() + "/data/profiles", need);
            if (!miss.empty()) return fatal_start_error(miss);
        }
        if (lreq.expert_profile.empty()) {   // the engine's own for this model, when it ships one
            const std::string prof = granite::platform::install_root() + "/data/profiles/" + key + ".prof";
            uint64_t bytes = 0;
            if (!key.empty() && granite::platform::file_size(prof, bytes) && bytes > 0) lreq.expert_profile = prof;
        }
        lreq.expert_cache = o.expert_cache;
        lreq.pool_workers = o.pool_workers;
        lreq.pool_affinity = o.pool_affinity;
        lreq.pool_affinity_given = o.pool_affinity_given;
        lreq.vram_reserve_mib = o.vram_reserve_given ? o.vram_reserve_mib : 0;
        lreq.spec = o.spec;
        lreq.drafter = o.drafter;
        lreq.engram = o.engram;
        lreq.kv = o.kv;
        lreq.diag_tp_check = o.diag_tp_check;
        const granite::model::Result r = adapter->start(lreq, started);
        if (!r.ok() || started.sessions.empty()) return fatal_start_error(r.message);
        std::vector<int64_t> stop;
        if (o.stop_eos) stop = o.eos_ids;
        if (started.model->context() != 0) o.max_context = started.model->context();
        if (o.serve) return granite::program::serve::run_session(o, model_file, *adapter, started);
        if (o.diag_batch_check) {   // every session's windows alone against the same windows batched, bitwise
            std::vector<granite::model::ModelSession*> ss;
            for (auto& s : started.sessions) ss.push_back(s.get());
            const std::vector<int32_t> prompt(o.tokens.begin(), o.tokens.end());
            granite::model::BatchCheck bc;
            const granite::model::Result r = granite::model::check_batch(ss.data(), (int) ss.size(), prompt, (int) std::max<int64_t>(o.max_new, 4),
                                                                       started.model->desc().n_vocab, bc);
            std::printf("%s", bc.report.c_str());
            if (!r.ok()) return fatal_start_error(r.message);
            std::printf("batch check: %d windows compared, %d differ: %s\n", bc.compared, bc.differ, bc.differ ? "FAILED" : "PASSED");
            return bc.differ ? 1 : 0;
        }
        return adapter_generate(started.sessions.front().get(), o.tokens, o.max_new, stop, o.images, o.image_at);
    } catch (const std::exception& e) {
        return fatal_start_error(e.what());
    }
}

}  // namespace granite::program::generate
