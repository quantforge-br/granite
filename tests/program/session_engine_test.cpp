// tests/program/session_engine_test.cpp - the serve loop over a stand-in model whose session parks no conversation (this binary run with
// --serve): with the conversation cache asked for, a request of another conversation is served and does not end the engine; a STOP ends
// the request it was sent for and no other; every refused picture is one line; a question after a cancelled or grammatically dead reply
// reads its last pick. CPU only.
#include "program/serve/session_engine.hpp"

#include "granite/core/checkpoint_regions.hpp"
#include "granite/core/model_format.hpp"
#include "granite/platform/file.hpp"
#include "granite/platform/memory.hpp"
#include "granite/platform/process.hpp"
#include "granite/platform/system.hpp"
#include "granite/program/engine_session.hpp"
#include "granite/program/options.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace granite;
using model::Result;

int failures = 0;
void check(bool ok, const char* what, const std::string& got) {
    std::printf("session_engine %-60s -> %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) std::printf("  got: [%s]\n", got.c_str());
    failures |= !ok;
}

constexpr int kVocab = 16;
constexpr auto kStep = std::chrono::milliseconds(2);   // a window's or a prompt token's time, for a line sent meanwhile to come in

/// Follows every token with the next id, or with the one after it where it is asked to draw. It has a running state and gives no cells, as the default session does. The
/// bytes of a picture are the reason it refuses it with.
class Session final : public model::ModelSession {
public:
    Result decode_window(const model::DecodeRequest& r) override {
        std::this_thread::sleep_for(kStep);
        if (r.logits) {   // an ASK draw: the question's first row (the reply's last pick) names the letter
            for (int i = 0; i < kVocab; ++i) r.logits[i] = i == first_ ? 1.0f : 0.0f;
            return {};
        }
        const int step = r.sampling && !r.sampling->greedy ? 2 : 1;
        for (int i = 0; r.row_tokens && i < r.n_tokens; ++i) r.row_tokens[i] = (r.tokens[i] + step) % kVocab;
        if (r.next_token) *r.next_token = (r.tokens[r.n_tokens - 1] + step) % kVocab;
        return {};
    }
    Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.n_tokens > 0) first_ = r.tokens[0];
        for (int i = 0; i < r.n_tokens && !(r.stop && r.stop()); ++i) {
            std::this_thread::sleep_for(kStep);
            if (r.progress) r.progress(i + 1);
        }
        return {};
    }
    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>&, int&, model::ImageGrid&) override {
        return {model::Status::Error, std::string((const char*) data, bytes).substr(1)};
    }
    Result set_logit_bias(const float*) override { return {}; }
    size_t running_bytes() const override { return 8; }
    Result running_state(int64_t, bool, core::RunningState& s) override {
        s.head.assign(8, 0);
        s.regions.clear();
        return {};
    }

private:
    int first_ = -1;   ///< the first token of the last prefill, which a question reads
};

class Model final : public model::LoadedModel {
public:
    Model() { desc_.arch = "stand-in", desc_.n_vocab = kVocab; }
    const model::ModelDesc& desc() const override { return desc_; }
    Result plan(const model::LoadRequest&, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) override { return {}; }
    Result attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) override { return {}; }

private:
    model::ModelDesc desc_;
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "stand-in"; }
    std::string validate(const GgufFile&) const override { return {}; }
    model::ModelDesc describe(const GgufFile&) const override { return {}; }
    int max_expert_cards() const override { return 0; }
    model::TokenNames token_names() const override { return {}; }
    PreTokenizer pretokenizer() const override { return {}; }
    program::grammar::ToolForm tool_form() const override { return {}; }
};

/// A scratch .granite file holding the stand-in tokenizer tables that `--grammar on` reads.
std::string write_grammar_model() {
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("session_engine_test_" + std::to_string((long long) platform::process_id()) + ".granite")).string();
    const std::string vocab =
        R"({"a":0,"{":1,"}":2,"\"":3,":":4,"0":5,"b":6,"1":7,"c":8,"d":9,"e":10,"f":11,"g":12,"h":13,"i":14,"j":15})";
    const std::string types = "[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]";
    const std::string names[2] = {"tokenizer/vocab.json", "tokenizer/token_type.json"};
    const std::string* parts[2] = {&vocab, &types};
    const uint64_t at[2] = {core::kSectionAlign,
                           (core::kSectionAlign + vocab.size() + core::kSectionAlign - 1) / core::kSectionAlign * core::kSectionAlign};
    const uint64_t total = at[1] + types.size();
    std::vector<uint8_t> bytes((size_t) total, 0);
    core::FileHeader h{};
    std::memcpy(h.magic, core::kModelMagic, sizeof h.magic);
    h.version = core::kModelVersion;
    h.n_sections = 2;
    h.file_bytes = total;
    std::memcpy(bytes.data(), &h, sizeof h);
    core::SectionEntry entries[2]{};
    for (size_t i = 0; i < 2; ++i) {
        std::memcpy(entries[i].name, names[i].data(), names[i].size());
        entries[i].offset = at[i];
        entries[i].bytes = parts[i]->size();
        std::memcpy(bytes.data() + (size_t) at[i], parts[i]->data(), parts[i]->size());
    }
    std::memcpy(bytes.data() + sizeof h, entries, sizeof entries);
    std::FILE* f = platform::open_file_utf8(path, "wb");
    if (!f) return {};
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    if (std::fclose(f) != 0 || !ok) return {};
    return path;
}

int serve() {
    platform::set_ram_reserve(0);   // no guard: what else runs here decides nothing
    const std::string model = write_grammar_model();
    core::ModelFile file;
    std::string ferr;
    if (model.empty() || !file.open(model, ferr)) {
        std::fprintf(stderr, "session_engine_test: %s\n", ferr.empty() ? "cannot write the scratch model" : ferr.c_str());
        if (!model.empty()) std::filesystem::remove(model);
        return 1;
    }
    program::CommonOptions o;
    o.max_context = 64;
    o.conversation_cache_mib = 64;
    o.conversation_cache_min_free_mib = 0;
    o.grammar = true;
    model::Started started;
    started.model = std::make_unique<Model>();
    started.sessions.push_back(std::make_unique<Session>());
    const int rc = program::serve::run_session(o, file, Adapter{}, started);
    std::filesystem::remove(model);
    return rc;
}

/// The engine's pipes, line by line.
struct Lines {
    platform::PipedChild child;
    std::string held;
    void send(const std::string& s) { (void) platform::pipe_write_all(child.in_fd, s.data(), s.size()); }
    /// The next line that starts with one of `verbs`; "" when none comes.
    std::string next(const std::vector<std::string>& verbs) {
        for (;;) {
            for (size_t end; (end = held.find('\n')) != std::string::npos;) {
                const std::string line = held.substr(0, end);
                held.erase(0, end + 1);
                for (const std::string& v : verbs)
                    if (line.rfind(v, 0) == 0) return line;
            }
            char part[4096];
            const int64_t n = platform::pipe_wait_readable(child.out_fd, 10000) ? platform::pipe_read(child.out_fd, part, sizeof part) : 0;
            if (n <= 0) return {};
            held.append(part, (size_t) n);
        }
    }
    /// The DONE line's words: DONE, the tokens written, the prompt's, two times, the end, ..., the prompt tokens read, two more.
    std::vector<std::string> done() { return program::split(next({"DONE", "ERR"}), ' '); }
};

void lines(const std::string& self, const std::string& log) {
    Lines e;
    std::string err;
    check(platform::spawn_piped({self, "--serve"}, log, e.child, err) && !e.next({"READY"}).empty(), "the engine starts over its pipes", err);

    // a STOP in the same write as its request, as when it comes in while the prompt's text is tokenized
    for (int i = 0; i < 5; ++i) {
        e.send("GEN 40 temperature=0 5\nSTOP\n");
        const std::vector<std::string> d = e.done();
        check(d.size() == 17 && d[5] == "cancel" && std::stoi(d[1]) < 40, "a STOP right behind its request ends it", d.empty() ? "" : d[0]);
    }
    e.send("STOP\n");
    e.send("GEN 3 temperature=0 5\n");
    const std::vector<std::string> d = e.done();
    check(d.size() == 17 && d[5] == "length" && d[1] == "3", "one between two requests does not end the next", d.empty() ? "" : d[0]);

    // a temperature that a logit cannot be divided by takes the best token, as 0 does
    for (const auto& [temperature, token] : {std::pair{"0", "T 6"}, {"1e-38", "T 6"}, {"0.01", "T 7"}}) {
        e.send(std::string("GEN 1 seed=1 temperature=") + temperature + " 5\n");
        const std::string line = e.next({"T ", "ERR"});
        check(line == token, "the temperature decides whether a token is drawn", std::string(temperature) + ": " + line);
        (void) e.done();
    }

    // stopped in its prompt: what was read of it is counted
    std::string ids = "1";
    for (int i = 0; i < 39; ++i) ids += "," + std::to_string(i % kVocab);
    e.send("GEN 3 temperature=0 " + ids + "\n");
    (void) e.next({"PP"});
    e.send("STOP\n");
    const std::vector<std::string> c = e.done();
    check(c.size() == 17 && c[5] == "cancel" && std::stoi(c[14]) > 0 && std::stoi(c[14]) < 39, "a prompt stopped on its way counts the tokens read",
          c.size() == 17 ? c[14] : "");

    // a question asked after a reply that stopped before its limit reads the last pick the reply wrote, not the one
    // before it; the same for a reply its grammar could not continue
    for (int kind = 0; kind < 2; ++kind) {
        int last = -1;
        std::vector<std::string> d;
        std::string endline;
        if (kind == 0) {
            e.send("GEN 50 temperature=0 5\n");
            int got = 0;
            for (;;) {
                const std::string line = e.next({"T ", "DONE", "ERR"});
                if (line.rfind("T ", 0) == 0) {
                    last = std::stoi(line.substr(2));
                    if (++got == 3) e.send("STOP\n");
                } else {
                    endline = line;
                    d = program::split(line, ' ');
                    break;
                }
            }
            check(d.size() == 17 && d[5] == "cancel", "a reply stopped while writing ends as cancel", endline);
        } else {
            e.send("GEN 10 logit_bias=3:-100 grammar={\"kind\":\"json_schema\",\"schema\":{\"enum\":[\"z\"]}} 5\n");
            for (;;) {
                const std::string line = e.next({"T ", "DONE", "ERR"});
                if (line.rfind("T ", 0) == 0) {
                    last = std::stoi(line.substr(2));
                } else {
                    endline = line;
                    d = program::split(line, ' ');
                    break;
                }
            }
            check(d.size() == 17 && d[5] == "error", "a reply its grammar cannot continue ends as error", endline);
        }
        std::string letters;
        for (int i = 0; i < kVocab; ++i) letters += (i ? "," : "") + std::to_string(i);
        e.send("ASK n=" + std::to_string(kind + 1) + " ids=10,11 letters=" + letters + "\n");
        const std::string a = e.next({"LETTER", "ASK ERR"});
        const std::vector<std::string> w = program::split(a, ' ');
        check(last >= 0 && w.size() >= 3 && w[0] == "LETTER" && std::stoi(w[2]) == last,
              kind == 0 ? "a question after a cancel reads the last pick" : "a question after a grammar error reads the last pick",
              a + " (last pick " + std::to_string(last) + ")");
    }

    // a reason that holds bytes of the file is one line, and an empty one is a refusal too
    const std::string image = (std::filesystem::temp_directory_path() / "session_engine_test.image").string();
    for (const std::string reason : {"a\nERR b", ""}) {
        std::ofstream(image, std::ios::binary) << "x" << reason;
        e.send("ENC " + image + " " + image + ".rows\n");
        const std::string line = e.next({"ENC", "ERR"});
        check(line == (reason.empty() ? "ENC ERR " : "ENC ERR a ERR b"), "a refused picture is one line", line);
        e.send("GEN 2 temperature=0 5\n");
        const std::vector<std::string> after = e.done();
        check(after.size() == 17 && after[1] == "2", "and the request after it gets its own reply", after.empty() ? "" : after[0]);
    }
    std::filesystem::remove(image);

    e.send("QUIT\n");
    if (platform::child_wait(e.child.child, 10000) < 0) platform::child_kill(e.child.child), (void) platform::child_wait(e.child.child, -1);
    platform::child_close(e.child.child);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--serve") == 0) return serve();
    platform::ignore_broken_pipe();   // an engine that ended is a failed request here
    const std::string log = (std::filesystem::temp_directory_path() / "session_engine_test.log").string();
    program::Engine engine;
    std::string err;
    check(engine.start(std::filesystem::absolute(argv[0]).string(), {}, log, err), "the engine starts", err);
    // prompts of one token: longer ones leave a checkpoint, which takes a device
    for (const int64_t token : {5, 9, 5}) {
        program::Done d;
        const bool ok = engine.request(" temperature=0", 3, {token}, d) && d.ok && d.generated == 3;
        check(ok, "a request of another conversation is served", d.err);
    }
    engine.stop();
    lines(std::filesystem::absolute(argv[0]).string(), log);
    std::filesystem::remove(log);
    return failures;
}
