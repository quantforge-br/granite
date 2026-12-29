// tests/program/session_engine_test.cpp - the serve loop over a stand-in model whose session parks no conversation (this binary run with
// --serve): with the conversation cache asked for, a request of another conversation is served and does not end the engine. CPU only.
#include "program/serve/session_engine.hpp"

#include "granite/core/checkpoint_regions.hpp"
#include "granite/platform/memory.hpp"
#include "granite/platform/process.hpp"
#include "granite/program/engine_session.hpp"
#include "granite/program/options.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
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

/// Follows every token with the next id. It has a running state and gives no cells, as the default session does.
class Session final : public model::ModelSession {
public:
    Result decode_window(const model::DecodeRequest& r) override {
        for (int i = 0; r.row_tokens && i < r.n_tokens; ++i) r.row_tokens[i] = (r.tokens[i] + 1) % kVocab;
        if (r.next_token) *r.next_token = (r.tokens[r.n_tokens - 1] + 1) % kVocab;
        return {};
    }
    Result prefill_chunk(const model::PrefillRequest&) override { return {}; }
    Result set_logit_bias(const float*) override { return {}; }
    size_t running_bytes() const override { return 8; }
    Result running_state(int64_t, bool, core::RunningState& s) override {
        s.head.assign(8, 0);
        s.regions.clear();
        return {};
    }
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

int serve() {
    platform::set_ram_reserve(0);   // no guard: what else runs here decides nothing
    program::CommonOptions o;
    o.max_context = 64;
    o.conversation_cache_mib = 64;
    o.conversation_cache_min_free_mib = 0;
    model::Started started;
    started.model = std::make_unique<Model>();
    started.sessions.push_back(std::make_unique<Session>());
    core::ModelFile file;
    return program::serve::run_session(o, file, Adapter{}, started);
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
    std::filesystem::remove(log);
    return failures;
}
