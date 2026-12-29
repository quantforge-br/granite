// Hy4.1-flash adapter: registers the architecture, validates and describes the file from its `hy_v4_flash.*` metadata, and
// loads the pack into a HyModel.
#include "granite/artifact/gguf_reader.hpp"
#include "granite/log.hpp"
#include "granite/model/flags.hpp"
#include "granite/program/options.hpp"
#include "models/hy_v4_flash/meta.hpp"
#include "models/hy_v4_flash/model.hpp"
#include "models/hy_v4_flash/pretok.hpp"

#include <string_view>

namespace granite::models::hy_v4_flash {
namespace {

// What the pack's tags end in: a release names its own, `<tool_calls:opensource>`.
std::string tag_word(const core::ModelFile& file) {
    constexpr std::string_view kHead = "\"<tool_calls";
    std::vector<uint8_t> vocab;
    std::string err;
    if (!file.read("tokenizer/vocab.json", vocab, err)) return {};
    const std::string_view text((const char*) vocab.data(), vocab.size());
    for (size_t at = text.find(kHead); at != text.npos; at = text.find(kHead, at + 1)) {
        const size_t from = at + kHead.size(), end = text.find('"', from);
        if (end != text.npos && end > from && text[end - 1] == '>') return std::string(text.substr(from, end - 1 - from));
    }
    return {};
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<HyModel>(); }
    // <tool_calls><tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>...</tool_calls>
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = f.trigger = tag("tool_calls");
        f.call_close = tag("/tool_calls");
        f.calls_share_block = true;
        f.calls_between = "";
        f.fn_open = tag("tool_call");
        f.fn_close = tag("/tool_call");
        f.param_open = tag("arg_key");
        f.param_mid_text = f.param_mid_value = tag("/arg_key") + tag("arg_value");
        f.param_close = f.text_end = tag("/arg_value");
        return f;
    }
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = tag("think");
        f.think_close = tag("/think");
        return f;
    }
    PreTokenizer pretokenizer() const override { return {"hy_v4", pretok, false}; }
    int max_expert_cards() const override { return 1; }   // the second card of tensor parallelism
    ImageInput image_input() const override { return {true, true, false}; }
    const char* model_name() const override { return "Hy4.1-flash"; }
    // the tokens' names end in a word of the release
    model::TokenNames token_names() const override {
        return {{"<\xef\xbd\x9c" "hy_end:*\xef\xbd\x9c>"}, "<\xef\xbd\x9c" "hy_start:*\xef\xbd\x9c>",
                "<\xef\xbd\x9c" "hy_image\xe2\x96\x81pad:*\xef\xbd\x9c>", "", ""};
    }
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        if (a == "--engram") {
            o.engram = args.next("--engram");
            return true;
        }
        if (a == "--kv") {
            o.kv = args.next("--kv");
            return true;
        }
        return a != "--drafter" && model::parse_draft_flag(a, args, o);
    }
    // the pack's drafter makes a whole block unless --spec caps the window or turns it off
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "int8" && o.kv != "basinkv") {
            log::error("granite hy_v4_flash", "--kv %s: expected int8 or basinkv", o.kv.c_str());
            return 2;
        }
        Pack p;
        std::string err;
        if (!o.model.empty() && !open_pack(o.model, p, err)) {
            log::error("granite hy_v4_flash", "%s", err.c_str());
            return 2;
        }
        if (!o.spec_given) o.spec = p.geo.draft.present ? kDraftBlock : 0;
        if (!o.model.empty()) word_ = tag_word(p.file);
        return std::nullopt;
    }

private:
    std::string tag(const char* name) const { return "<" + std::string(name) + word_ + ">"; }
    mutable std::string word_;   // what the pack's tags end in
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace granite::models::hy_v4_flash
