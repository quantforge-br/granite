// tests/program/session_engine_test.cpp - the serve loop over a stand-in model whose session parks no conversation: with the conversation
// cache asked for, a request of another conversation is served and the engine ends as told, and does not end on an error. CPU only.
#include "program/serve/session_engine.hpp"

#include "granite/core/checkpoint_regions.hpp"
#include "granite/platform/memory.hpp"
#include "granite/program/options.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace granite;
using model::Result;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("session_engine %-60s -> %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

constexpr int kVocab = 16;

/// Follows every token with the next id. It has a running state and gives no cells, as the default session does.
class Session final : public model::ModelSession {
public:
    explicit Session(int& rows) : rows_(rows) {}
    Result decode_window(const model::DecodeRequest& r) override {
        rows_ += r.n_tokens;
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

private:
    int& rows_;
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

}  // namespace

int main() {
    platform::set_ram_reserve(0);   // no guard: what else runs here decides nothing
    program::CommonOptions o;
    o.max_context = 64;
    o.conversation_cache_mib = 64;
    o.conversation_cache_min_free_mib = 0;

    // Prompts of one token: longer ones leave a checkpoint, which takes a device. The pipe stays open, since its end stops a request.
    const char lines[] = "GEN 3 5\nGEN 3 9\nQUIT\n";
    int in[2];
    if (pipe(in) != 0 || dup2(in[0], 0) != 0 || write(in[1], lines, std::strlen(lines)) != (ssize_t) std::strlen(lines)) {
        std::perror("standard input");
        return 1;
    }
    int rows = 0;
    model::Started started;
    started.model = std::make_unique<Model>();
    started.sessions.push_back(std::make_unique<Session>(rows));
    core::ModelFile file;
    const int code = program::serve::run_session(o, file, Adapter{}, started);
    check(rows == 6, "both conversations are decoded");
    check(code == 0, "the engine ends as told");
    return failures;
}
