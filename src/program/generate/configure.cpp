#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "granite/model/adapter.hpp"
#include "granite/models/builtin.hpp"
#include "granite/program/gpu_select.hpp"
#include "granite/program/options.hpp"

#include <memory>
#include <vector>

namespace granite::program::generate {

namespace cli = granite::program::cli;

int run(int argc, char** argv) {
    granite::models::register_builtin_models();
    std::unique_ptr<granite::program::CommonOptions> options;
    const granite::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    granite::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<granite::program::GpuCard> chosen_cards;
    const int expert_cards = adapter != nullptr ? adapter->max_expert_cards() : granite::model::max_expert_cards();
    if (const auto code = cli::select_gpus(common, chosen_cards, expert_cards + 1)) return *code;
    // ---- where every loader reads from: the sections of the .granite file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    return run_session_model(common, *adapter);
}

}
