// Nemotron Cascade 3 30B A3B adapter: registers the architecture, validates and describes the file from its
// `nemotron_h.*` metadata, and loads the pack into a NemotronModel.
#include "granite/artifact/gguf_reader.hpp"
#include "granite/model/flags.hpp"
#include "granite/program/options.hpp"
#include "granite/program/qwen_forms.hpp"
#include "models/nemotron_h/meta.hpp"
#include "models/nemotron_h/model.hpp"

#include "pretok_cased.hpp"

namespace granite::models::nemotron_h {
namespace {

// The release's split is the cased-letter expression without the contractions, a digit a piece
// (program/tokenizer/pretok_cased.hpp).
void pretok_nemotron_h(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, false, 1});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NemotronModel>(); }
    // <tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>, as Qwen's models write it, and
    // a newline after every call, the last too
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f = program::qwen_tool_form();
        f.calls_end = "\n";
        return f;
    }
    PreTokenizer pretokenizer() const override { return {"nemotron_h", pretok_nemotron_h, true}; }
    int max_expert_cards() const override { return 1; }   // the second card of tensor parallelism
    const char* model_name() const override { return "Nemotron Cascade 3 30B A3B"; }
    const char* community_quant() const override { return "Q5"; }
    const char* community_kv() const override { return "fp16"; }
    model::TokenNames token_names() const override { return {{"<|im_end|>", "</s>"}, "<|im_start|>", "", "", "assistant"}; }
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        return model::parse_draft_flag(a, args, o);
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.spec_given) o.spec = o.drafter.empty() ? 0 : kBlock;
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace granite::models::nemotron_h
