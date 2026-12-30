#include "help.hpp"

#include "granite/log.hpp"
#include "granite/model/adapter.hpp"
#include "granite/program/options.hpp"

#include <string>
#include <vector>

namespace granite::program::cli {
namespace {

// Which of --vision, --mmproj and --vision-external each model of this build takes (ModelAdapter::image_input),
// wrapped under the options' text column.
std::string image_flags_by_model() {
    std::vector<std::string> words = {"Of", "these", "three,", "each", "model", "of", "this", "build", "takes:"};
    const std::vector<std::string> names = model::adapter_names();
    for (size_t i = 0; i < names.size(); ++i) {
        const model::ModelAdapter::ImageInput in = model::find_adapter(names[i])->image_input();
        std::vector<std::string> flags;
        if (in.encoder) flags.push_back("--vision");
        if (in.projector_file) flags.push_back("--mmproj");
        if (in.rows) flags.push_back("--vision-external");
        if (flags.empty()) flags.push_back("none");
        words.push_back(names[i]);
        for (size_t f = 0; f < flags.size(); ++f)
            words.push_back(flags[f] + (f + 1 < flags.size() ? "," : i + 1 < names.size() ? ";" : ""));
    }
    const std::string indent(23, ' ');
    std::string text, line = indent;
    for (const std::string& w : words) {
        if (line.size() > indent.size() && line.size() + 1 + w.size() > 101) {
            text += line + "\n";
            line = indent;
        }
        line += (line.size() > indent.size() ? " " : "") + w;
    }
    return text + line + "\n";
}

}  // namespace

void usage() {
    granite::log::raw("granite serve --config FILE [--python PY] [server args...]\n"
                 "granite serve MODEL.granite [--python PY] [server args...]\n"
                 "    runs the Python server (serve/) over this binary: the server reads its options and the engine flags\n"
                 "    from the config file and the command line (the model is the config's or MODEL.granite, which stands\n"
                 "    for --model); --python defaults to .venv/bin/python in the source tree, else python3; the other\n"
                 "    arguments go to the server.  It runs in the source tree; --model, --config, --drafter, --engram and --mmproj\n"
                 "    paths are made absolute.\n"
                 "granite generate --model FILE.granite --tokens \"1,2,3\" [options]\n"
                 "\n"
                 "  --model FILE         the .granite model file, or llama.cpp's GGUF of the model (required): the\n"
                 "                       weights, the tokenizer, the drafter and the vision projector come from it,\n"
                 "                       unless --drafter or --mmproj names another file; the expert profile from\n"
                 "                       --expert-profile, else data/profiles\n"
                 "  --expert-profile P   the expert profile to place at start (the format of data/profiles)\n"
                 "                       instead of the engine's own for the model\n"
                 "  --tokens LIST        the prompt as comma-separated token IDS (required)\n"
                 "  --tokens-file PATH   pretokenized prompt, commas or whitespace (alternative to --tokens)\n"
                 "  --kv FORMAT          attention cache storage: fp16, fp8, int8 or basinkv (the model's own form,\n"
                 "                       most of it in pinned RAM); which forms and which default are the model's\n"
                 "                       (docs/models)\n"
                 "  --serve              stay resident and take requests on stdin (the server's mode)\n"
                 "  --gpu A,B,..|auto    the GPUs to use, as nvidia-smi numbers them (within CUDA_VISIBLE_DEVICES when\n"
                 "                       set): exactly these, the first the main card; a second card runs tensor\n"
                 "                       parallel.  auto = every sm_86 card, the fastest as main.  Default: GPU 0 alone\n"
                 "  --gpu-plan           print the --gpu choice as one JSON line and exit (no model needed)\n"
                 "  --stop-eos           stop when the model emits an end-of-turn token\n"
                 "  --eos-ids LIST       the end-of-turn token ids for --stop-eos (default the pack's); implies it\n"
                 "  --prompt-cache-root N  --serve: checkpoint a prompt's first turn boundary when it is at least N tokens\n"
                 "                       long (default 2048, 0 = never)\n"
                 "  --max-new N          tokens to generate (default 16)\n"
                 "  --max-context N      KV/state capacity (default %lld)\n"
                 "  --vision             --serve takes images, encoded in this process by the model's own encoder from\n"
                 "                       its weights (the pack's, the model file's vision/mmproj or --mmproj, read in\n"
                 "                       place).  An encoder that borrows its region from the experts gives it back\n"
                 "                       after each ENC request; a card encoder keeps it on the main card, and the\n"
                 "                       CPU encoder keeps none.  A model with no encoder in the engine refuses it\n"
                 "  --mmproj FILE        the vision projector GGUF for --vision instead of the model file's encoder\n"
                 "                       (the mmproj of llama.cpp's GGUF releases of the model, read in place); a\n"
                 "                       projector of another type stops the start\n"
                 "  --vision-external    --serve takes images whose embeddings come with each GENI request from\n"
                 "                       another encoder (granite-vision --model FILE: the server's --vision cpu or\n"
                 "                       a GPU number); no encoder is staged\n"
                 "%s"
                 "  --prompt-cache N     --serve: keep N conversation checkpoints between requests (default 6;\n"
                 "                       0 = read every prompt from the start)\n"
                 "  --conversation-cache-mib N  --serve: RAM budget for parked conversations (default 0 = off)\n"
                 "  --conversation-cache-slots N  --serve: at most N parked conversations (default 4)\n"
                 "  --conversation-cache-min-free-mib N  --serve: physical RAM floor when parking (default 2560)\n"
                 "  --ram-reserve-mib N  RAM left free for the rest of the system (default 2048); the --serve RAM guard\n"
                 "                       holds it (0 = keep nothing, guard off)\n"
                 "  --conversation-cache-min-tokens N  --serve: park only conversations of at least N tokens (default 0 = park every one)\n"
                 "  --conversation-cache-disk-mib N  --serve: park conversations on disk, at most N MiB, and read them back\n"
                 "                       when a prompt starts with one, also after a restart (default 0 = off)\n"
                 "  --conversation-cache-dir DIR  --serve: the disk tier's folder (required with a budget unless the\n"
                 "                       server starts the engine, which uses the model cache folder)\n"
                 "  --batch N / --slots N  --serve (opt-in): up to N requests decode together in batch slots (2..8),\n"
                 "                       each slot with its own session (VRAM like the main one)\n"
                 "  --turn-token ID      --serve: the token that opens a chat turn (default the pack's)\n"
                 "  --tail-role-token ID --serve: a turn of this role right before the last turn is left out of\n"
                 "                       the conversation checkpoint (a trailing effort turn; default -1 = off)\n"
                 "  --spec N             speculative decoding: verify windows of at most N tokens (the last accepted\n"
                 "                       token plus up to N-1 drafts, sized per window by the drafts' joint chance\n"
                 "                       of acceptance against a threshold adapted per request); 0 or 1 = no\n"
                 "                       speculation (default: the window the drafter names, 8 with most drafters;\n"
                 "                       0 without a drafter)\n"
                 "  --grammar on|off     --serve: enforce a request's \"grammar\" (tool-call, JSON-schema or JSON-object\n"
                 "                       grammar) on the sampled tokens; the vocabulary comes from the pack.  Default off\n"
                 "  --drafter FILE       the drafter from FILE instead of the model file: a .granite that carries\n"
                 "                       one, or Unsloth's DSpark GGUF of the model (architecture dflash)\n"
                 "  --engram FILE        the n-gram table (a GGUF of its own) of a model that has one: read from the drive a\n"
                 "                       few rows a token, never loaded, so keep it on the fastest one\n"
                 "  --draft-log FILE     one line per decode window for draft-policy study\n"
                 "  --ppl-base FILE      llama.cpp KL-divergence base for ppl= requests\n"
                 "  --ppl-out FILE       where ppl= and score= requests write their per-row lines\n"
                 "  --expert-cache N|auto  one card: keep N experts on the card and the least routed in RAM (a\n"
                 "                       diagnostic).  auto (the default) = every expert that fits beside the context\n"
                 "  --vram-reserve-mib N  --serve: the VRAM a lend request without a figure keeps free\n"
                 "                       (POST /v1/vram {\"reserve_mib\": null}; default 0)\n"
                 "  --pool-workers N     CPU expert pool worker count.  Auto when not set: every physical core\n"
                 "                       except the one the host loop spins on (on a hybrid CPU, with --pool-affinity\n"
                 "                       auto: P-cores minus 1 plus half the E-cores; p-cores: P-cores minus 1),\n"
                 "                       lowered so the workers and the host thread fit a cgroup CPU quota\n"
                 "                       (container CPU limit).\n"
                 "  --pool-affinity MODE Which cores size the worker pool (workers are not pinned): all (one\n"
                 "                       worker per physical core), auto (hybrid CPUs: the P-cores minus the\n"
                 "                       host's, plus half the E-cores) or p-cores (the P-cores minus the host's).\n"
                 "                       Auto when not set.\n", (long long) granite::program::kDefaultContext,
                 image_flags_by_model().c_str());
}

}  // namespace granite::program::cli
