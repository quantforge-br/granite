// Qwen4-35B-A3B adapter: registers the architecture, validates and describes the file from its `qwen4exp.*` metadata,
// and loads the pack into a QwenModel.
#include "granite/artifact/gguf_reader.hpp"
#include "granite/ggml/ggml.h"
#include "granite/log.hpp"
#include "granite/model/flags.hpp"
#include "granite/program/options.hpp"
#include "granite/program/qwen_forms.hpp"
#include "models/qwen4exp/dflash2.hpp"
#include "models/qwen4exp/meta.hpp"
#include "models/qwen4exp/model.hpp"
#include "models/qwen4exp/pack.hpp"

namespace granite::models::qwen4exp {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<QwenModel>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    // the pack's tokenizer is tiktoken-encoded: Qwen3.5's split, and a piece that is a vocabulary entry is that token
    PreTokenizer pretokenizer() const override { return {"qwen4", program::tokenizer::pretok_qwen35, true}; }
    int max_expert_cards() const override { return 1; }
    const char* model_name() const override { return "Qwen4-35B-A3B"; }
    ImageInput image_input() const override { return {true, false, false}; }   // granite-vision's rows only
    const char* community_quant() const override { return "NVFP4"; }
    const char* community_kv() const override { return "int8"; }
    model::TokenNames token_names() const override { return program::qwen_token_names(); }

    // --kv: INT8 on device or backed by pinned RAM; --spec, --draft-log: the drafter's
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        if (a == "--kv") {
            o.kv = args.next("--kv");
            return true;
        }
        return a != "--drafter" && model::parse_draft_flag(a, args, o);
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "int8" && o.kv != "basinkv") {
            granite::log::error("granite qwen4exp", "--kv %s: expected int8 or basinkv", o.kv.c_str());
            return 2;
        }
        // the pack's drafter makes a whole block unless --spec caps the window or turns it off
        Pack p;
        std::string err;
        const bool opened = !o.model.empty() && open_pack(o.model, p, err);
        const bool present = opened && p.dflash2.present;
        if (opened && !p.experts.empty()) {
            const auto family = [](int type) {
                if (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_Q4_0) return type;
                return -1;  // the IQ pairs accepted by read_experts
            };
            const int first = family(p.experts.front().gu_type);
            o.community_quant = first == GGML_TYPE_NVFP4 ? "NVFP4" : first == GGML_TYPE_Q4_0 ? "Q4_0" : "GSQ-RCO-IQ3_S";
            for (const auto& layer : p.experts)
                if (family(layer.gu_type) != first) o.community_quant = "mixed";
        }
        if (!o.spec_given) o.spec = present ? kDfBlock : 0;
        if (o.spec >= 2 && !present) {
            granite::log::warn("granite qwen4exp", "--spec %d off: the pack has no DFlash 2 drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace granite::models::qwen4exp
