// tests/model/adapter_builtin_test.cpp - the program's own registration: every adapter the build holds, once each. Linking
// the models needs the CUDA runtime, so this runs where that is installed; no GPU work.
#include "granite/model/adapter.hpp"
#include "granite/models/builtin.hpp"

#include <cstdio>
#include <string>

int main() {
    using namespace granite;
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    models::register_builtin_models();
    models::register_builtin_models();
    // GRANITE_MODELS decides which adapters exist: each built model is registered once, each left out is refused by name
    size_t built = 0;
    const auto expect = [&](const char* arch, bool is_built) {
        built += is_built ? 1 : 0;
        check((model::find_adapter(arch) != nullptr) == is_built, is_built ? "a built model is registered" : "a model left out is not registered");
        if (!is_built) {
            const std::string why = model::unavailable_architecture(arch);
            check(why.find("left out") != std::string::npos && why.find("GRANITE_MODELS=") != std::string::npos &&
                      why.find(std::string("-DGRANITE_MODELS=\"")) != std::string::npos && why.find(arch) != std::string::npos,
                  "a model left out is refused with the option that adds it");
        }
    };
    // upstream's other models are not granite's: unknown architectures, refused as such
    for (const char* arch : {"deepseek41", "qwen35", "hy4flash"}) {
        check(model::find_adapter(arch) == nullptr, "a model granite does not ship is not registered");
        check(model::unavailable_architecture(arch).find("no model adapter is registered") != std::string::npos,
              "a model granite does not ship is refused as unknown");
    }
#ifdef GRANITE_MODEL_INKLING2
    expect("inkling2", true);
#else
    expect("inkling2", false);
#endif
#ifdef GRANITE_MODEL_QWEN4EXP
    expect("qwen4exp", true);
#else
    expect("qwen4exp", false);
#endif
#ifdef GRANITE_MODEL_MISTRAL5
    expect("mistral5", true);
#else
    expect("mistral5", false);
#endif
#ifdef GRANITE_MODEL_MUSE_GLIMMER
    expect("muse_glimmer", true);
#else
    expect("muse_glimmer", false);
#endif
#ifdef GRANITE_MODEL_NEMOTRON_H
    expect("nemotron_h", true);
#else
    expect("nemotron_h", false);
#endif
#ifdef GRANITE_MODEL_HY_V4_FLASH
    expect("hy_v4_flash", true);
#else
    expect("hy_v4_flash", false);
#endif
    check(model::adapter_names().size() == built, "registering twice keeps one adapter per name");
    for (const std::string& name : model::adapter_names()) {
        const model::ModelAdapter::ImageInput in = model::find_adapter(name)->image_input();
        check(in.rows || !(in.encoder || in.projector_file), "a model that encodes pictures reads their rows");
    }
    return failures ? 1 : 0;
}
