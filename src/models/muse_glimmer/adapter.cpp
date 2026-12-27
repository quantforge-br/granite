// Muse Glimmer adapter: registers the architecture, validates and describes the file from its `muse_glimmer.*`
// metadata, and loads the pack into a MuseModel.
#include "granite/artifact/gguf_reader.hpp"
#include "granite/log.hpp"
#include "granite/model/flags.hpp"
#include "granite/program/options.hpp"
#include "models/muse_glimmer/meta.hpp"
#include "models/muse_glimmer/model.hpp"

#include "pretok_cased.hpp"

namespace granite::models::muse_glimmer {
namespace {

// The release's split is the cased-letter expression with the contractions, its digits in groups of three from the
// run's start (program/tokenizer/pretok_cased.hpp).
void pretok_muse_glimmer(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<MuseModel>(edit_); }
    ImageInput image_input() const override { return {true, true, true}; }

    // A call is its own message, addressed to the tool, of one block:
    //   <atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="P">VALUE</atem:parameter>\n</atem:invoke>\n
    //   </atem:function_calls>
    // The block starts a call only as a message's whole body, right after its ` to=NAME` header (the control token
    // between them is no text): the same words inside the reasoning are text.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<atem:function_calls>\n";
        f.call_close = "</atem:function_calls>";
        f.fn_open = "<atem:invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</atem:invoke>\n";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.trigger_pattern = " to=[^\\s<]+(<atem:function_calls>)";
        f.trigger_reach = 256;
        return f;
    }
    // A reply is a list of messages, <|start|>assistant to=RECIPIENT<|message|>TEXT<|eom|>: the thinking to `self`, the
    // answer to `user`, text ahead of a call to `commentary`, a call to its tool. The prompt ends with the first <|start|>assistant.
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.header = "<|start|>";
        f.name = "assistant";
        f.think_open = " to=self";
        f.think_close = "<|eom|>";
        f.answer_open = " to=user";
        f.note_open = " to=commentary";
        f.call_to = " to=";
        f.body = "<|message|>";
        return f;
    }
    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "muse_glimmer";
        p.split = pretok_muse_glimmer;
        p.ignore_merges = true;
        return p;
    }
    int max_expert_cards() const override { return 1; }   // the second card of tensor parallelism
    const char* model_name() const override { return "Muse Glimmer 1.5 30B"; }
    const char* community_quant() const override { return "INT4"; }
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        if (a == "--edit") { edit_.path = args.next("--edit"); return true; }
        if (a == "--edit-strength") { edit_.strength = args.next("--edit-strength"); return true; }
        if (a == "--kv") { o.kv = args.next("--kv"); return true; }
        return a != "--drafter" && model::parse_draft_flag(a, args, o);
    }
    // the pack's drafter makes a whole block unless --spec caps the window or turns it off
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "basinkv") {
            granite::log::error("granite muse_glimmer", "--kv %s: the cache has the one form the model was trained with; "
                                "basinkv keeps in RAM what only prompts read of it", o.kv.c_str());
            return 2;
        }
        Pack p;
        std::string err;
        if (!o.model.empty() && !open_pack(o.model, p, err)) {
            granite::log::error("granite muse_glimmer", "%s", err.c_str());
            return 2;
        }
        const int block = p.geo.draft.block;
        if (p.geo.gguf) o.community_quant.clear();   // the pack's name has its type, or nothing does
        if (!o.spec_given) o.spec = block;
        if (o.spec >= 2 && block == 0) {
            granite::log::error("granite muse_glimmer", "--spec %d: the pack has no drafter", o.spec);
            return 2;
        }
        return std::nullopt;
    }
    // <|eot|> ends a turn (<|eom|> only a message of it), <|start|> opens a message and the word after it names who
    // writes it, runs of <|patch|> hold a picture's rows.
    model::TokenNames token_names() const override {
        return {{"<|end_of_text|>", "<|eot|>"}, "<|start|>", "<|patch|>", "", "assistant"};
    }
    mutable EditOptions edit_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace granite::models::muse_glimmer
