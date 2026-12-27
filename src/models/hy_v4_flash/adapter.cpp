// Hy4.1-flash adapter: registers the architecture, validates and describes the file from its `hy_v4_flash.*` metadata, and
// loads the pack into a HyModel.
#include "granite/artifact/gguf_reader.hpp"
#include "granite/log.hpp"
#include "granite/model/flags.hpp"
#include "granite/program/options.hpp"
#include "models/hy_v4_flash/meta.hpp"
#include "models/hy_v4_flash/model.hpp"
#include "models/hy_v4_flash/pretok.hpp"

namespace granite::models::hy_v4_flash {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<HyModel>(); }
    // <tool_calls><tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call></tool_calls>
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<tool_calls><tool_call>";
        f.call_close = "</tool_call></tool_calls>";
        f.param_open = "<arg_key>";
        f.param_mid_text = f.param_mid_value = "</arg_key><arg_value>";
        f.param_close = f.text_end = "</arg_value>";
        f.trigger = "<tool_calls>";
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
        return a != "--drafter" && model::parse_draft_flag(a, args, o);
    }
    // the pack's drafter makes a whole block unless --spec caps the window or turns it off
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        Pack p;
        std::string err;
        if (!o.model.empty() && !open_pack(o.model, p, err)) {
            log::error("granite hy_v4_flash", "%s", err.c_str());
            return 2;
        }
        if (!o.spec_given) o.spec = p.geo.draft.present ? kDraftBlock : 0;
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace granite::models::hy_v4_flash
