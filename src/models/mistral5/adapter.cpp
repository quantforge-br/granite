// Mistral 5 adapter: registers the architecture, validates and describes the file from its `mistral5.*` metadata, and
// loads the pack into a Mistral5Model.
#include "granite/artifact/gguf_reader.hpp"
#include "granite/kernels/window_segs.hpp"
#include "granite/log.hpp"
#include "granite/model/flags.hpp"
#include "granite/program/options.hpp"
#include "models/mistral5/meta.hpp"
#include "models/mistral5/model.hpp"

#include "pretok_cased.hpp"

#include <algorithm>

namespace granite::models::mistral5 {
namespace {

// The release's Tekken expression: the cased letter runs without contractions, the digits in groups of three from the
// run's end (program/tokenizer/pretok_cased.hpp).
void pretok_mistral5(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Mistral5Model>(tp_, edit_); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "mistral5"}; }

    // A call: [TOOL_CALLS]NAME[ARGS]{json arguments}, each call with its own [TOOL_CALLS].
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "[TOOL_CALLS]";
        f.fn_mid = "[ARGS]";
        f.json_args = true;
        f.trigger = "[TOOL_CALLS]";
        return f;
    }
    // A reply's thinking: [THINK] ... [/THINK], then the answer (the model writes [THINK] itself).
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "[THINK]";
        f.think_close = "[/THINK]";

        return f;
    }
    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "mistral5";
        p.split = pretok_mistral5;
        p.ignore_merges = true;
        return p;
    }
    int max_expert_cards() const override { return 1; }
    const char* model_name() const override { return "NemoChonk Nano 95B A7B Preview"; }
    ImageInput image_input() const override { return {true, true, true}; }   // Pixtral: the pack's or a pixtral --mmproj
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        if (a == "--edit") { edit_.path = args.next("--edit"); return true; }
        if (a == "--edit-strength") { edit_.strength = args.next("--edit-strength"); return true; }
        if (a == "--kv") { o.kv = args.next("--kv"); return true; }
        if (a == "--expert-mode") {
            const std::string mode = args.next("--expert-mode");
            if (mode != "tp" && mode != "peer") return false;
            tp_ = mode == "tp";
            return true;
        }
        return model::parse_draft_flag(a, args, o);
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp8" && o.kv != "int8" && o.kv != "basinkv") {
            log::error("granite mistral5", "--kv %s: expected fp8, int8 or basinkv", o.kv.c_str());
            return 2;
        }
        if (!o.spec_given) o.spec = o.drafter.empty() ? 0 : 8;
        return std::nullopt;
    }
    model::TokenNames token_names() const override { return {{"</s>"}, "[INST]", "[IMG]", "", ""}; }
private:
    mutable bool tp_ = false;
    mutable EditOptions edit_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace granite::models::mistral5
