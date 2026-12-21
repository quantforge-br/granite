// include/granite/model/adapter.hpp - the seam between the shared engine and one model.
//
// Shared code (core, kernels, tiers, cache, server) sees a model only through `ModelDesc` and this interface.
// Each model lives in src/models/<arch>/ and registers an adapter under its architecture name. Shared code
// never includes a model's headers, and models never include each other (tools/check_model_layering.sh).
#pragma once

#include "granite/core/checkpoint_regions.hpp"
#include "granite/kernels/cpu/pool.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/program/grammar/reply_form.hpp"
#include "granite/program/grammar/tool_form.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace granite {
class GgufFile;
}
namespace granite::core {
struct ConversationKv;
class LoadPlan;
}
namespace granite::program {
struct CommonOptions;
struct GpuCard;
struct ProbeEnv;
}

namespace granite::model {

/// Geometry of the model as shared code needs it. A model fills what it has; the rest stays zero.
struct ModelDesc {
    std::string arch;
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t n_vocab = 0;
    int64_t n_expert = 0;        ///< routed experts per layer
    int64_t n_expert_used = 0;   ///< router top-k
    int64_t n_ff_exp = 0;        ///< routed expert hidden width
    int64_t n_expert_shared = 0;
    int64_t context_length = 0;  ///< the longest context the model supports (0: not stated)
    /// ggml type id of the gate/up/down blobs of one routed expert, per layer (empty: read from the tensors).
    std::vector<int32_t> expert_gate_up_type;
    std::vector<int32_t> expert_down_type;
};

/// A per-token side table read from storage (a per-layer embedding or an Engram table).
struct SideTableSpec {
    enum class Kind { Ple, Engram };
    Kind kind = Kind::Ple;
    std::string tensor;          ///< tensor name in the pack
    int64_t row_values = 0;
    int64_t rows = 0;
};

/// Tokenizer source: where the vocabulary lives and which chat template family the server uses.
struct TokenizerSpec {
    std::string vocab_key;       ///< metadata key holding the token list
    std::string chat_format;     ///< server-side chat format name
};

/// Outcome of a model operation.
/// Refused: the request cannot run (no room for its positions) and the session holds what it held before it; the engine
/// answers ERR and serves the next request. Error: the session cannot go on.
enum class Status { Ok, NotImplemented, Error, Refused };

struct Result {
    Status status = Status::Ok;
    std::string message;
    bool ok() const { return status == Status::Ok; }
};

struct LoadRequest {
    std::vector<std::string> paths;   ///< pack or GGUF shards
    std::string diag_dump;            ///< diagnostic: directory for per-layer tensor dumps (empty = off)
    std::vector<int> peer_devices;    ///< CUDA devices of the expert tier cards after the main one
    int64_t max_context = 0;          ///< --max-context, or the default every model shares
    int sessions = 1;                 ///< sessions the model will be asked for (--batch)
    bool vision = false;              ///< --vision or --vision-external: requests may carry images (each slot keeps buffers for one)
    bool vision_encoder = false;      ///< --vision: the model's own encoder runs in the engine (--vision-external: rows only)
    std::string mmproj;               ///< --mmproj: the vision projector's file (empty: the model file's own section)
    std::string expert_profile;       ///< the routing order of the experts (empty: the file's own order)
    int expert_cache = 0;             ///< VRAM expert slots over all layers (0 or -1: from the free memory)
    int pool_workers = 0;             ///< CPU pool workers (0: the start-up pick, kernels::cpu::start_pool_workers)
    kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
    bool pool_affinity_given = false;
    int vram_reserve_mib = 0;         ///< VRAM the main card leaves free beyond what the model needs (0: none)
    int spec = 0;                     ///< rows a decode window may hold (0 or 1: one)
    std::string drafter;              ///< --drafter: the drafter's file (empty: the model file's own)
    std::string kv;                   ///< --kv: the KV storage as the model names it, checked by its flags (empty: default)
    bool diag_tp_check = false;       ///< diagnostic: after each call a tensor-parallel model checks its cards hold the same state
};

struct DecodeRequest {
    const int32_t* tokens = nullptr;  ///< window of tokens, row 0 is the next position
    int n_tokens = 0;
    int64_t pos = 0;
    int32_t* next_token = nullptr;    ///< greedy token after the window's last row (optional)
    /// The pick after each row (optional, [n_tokens]). The window's rows then stay until a later call starts at an earlier
    /// position, which drops those past it.
    int32_t* row_tokens = nullptr;
    float* logits = nullptr;          ///< n_vocab logits after the window's last row (optional)
    const kernels::SamplerParams* sampling = nullptr;   ///< how next_token is drawn (null: greedy)
    const int32_t* history = nullptr; ///< per row, the last `history_len` tokens the pick follows (host), for the penalties
    int history_len = 0;
    /// Rows 1 .. n_tokens-1 are the drafts the session's own drafter left last (draft_end), in order. A sampled window may
    /// then keep each by the drafter's proposal (speculative sampling) instead of comparing it with its own draw.
    bool drawn_drafts = false;
    /// Rows 1 .. n_tokens-1 are the first drafts of the tree the session's drafter left last (draft_tree), in its order. A
    /// session that reads them as a tree writes the number of drafts it kept here: row_tokens[0 .. kept] then holds the
    /// picks after the token before the drafts and after each kept draft (so its first `kept` are the kept drafts), and
    /// the session stands as after a window of those rows alone. Left as it was, the rows were read as a path.
    int* tree_accepted = nullptr;
    /// The window's first rows that are prompt tokens: a session may leave their picks and logits out.
    int forced = 0;
    /// The window's last row is a guess of the pick before it (ModelSession::takes_guess): the conversation goes on either
    /// after the window or at that row's position, which drops the row.
    bool guess = false;
    /// Every row is a guess of how the next prompt goes on (ModelSession::reads_ahead), read with no pick: the conversation
    /// goes on after the window or at any of its rows' positions, which drops the rows from there on.
    bool ahead = false;
};

struct PrefillRequest {
    const int32_t* tokens = nullptr;
    int n_tokens = 0;
    int64_t pos = 0;
    /// Positions between these tokens and the read's stop, -1 unknown. State is saved or resumed only at that stop: a model
    /// may leave rows further back short of its last layers.
    int64_t rows_after = -1;
    std::function<void(int)> progress;   ///< optional: called with the tokens of this request read so far
    std::function<void(int)> live;       ///< optional: an estimate of the same, from a driver thread, inside a chunk
    std::function<bool()> stop;          ///< optional: true ends the read at a chunk's end; nothing can continue from there
    int total_tokens = 0;                ///< what the whole prompt still has to read, this part included: sizes the workspaces
    bool more = false;                   ///< another part follows: the workspaces stay until end_prompt()
};

/// The merged tokens of an encoded picture or video group: `nx` across, `ny` down (0: placed as a sequence).
struct ImageGrid {
    int nx = 0, ny = 0;
};

/// Model-owned per-conversation state (recurrent state, KV, windows).
class ModelSession {
public:
    virtual ~ModelSession() = default;
    virtual Result decode_window(const DecodeRequest& r) = 0;
    virtual Result prefill_chunk(const PrefillRequest& r) = 0;
    /// The rows a decode_batch call holds in all; 0: this model's sessions do not batch their windows.
    virtual int batch_rows() const { return 0; }
    /// The windows reqs[0..n) of the distinct sessions[0..n) (sessions of one model, this one among them) as one batch, the
    /// model's weights read once: each session ends as after its own decode_window(reqs[i]). The windows' rows total at most
    /// batch_rows().
    virtual Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
        for (int i = 0; i < n; ++i)
            if (Result r = sessions[i]->decode_window(reqs[i]); !r.ok()) return r;
        return {};
    }
    /// Takes the memory the session will hold (expert tiers), so the first request does not wait for it.
    virtual Result prepare() { return {}; }
    /// The prompt is read: workspaces a part kept with `more` go back.
    virtual void end_prompt() {}
    /// A logit bias (device copy, n_vocab floats) for the next draws; null clears it.
    virtual Result set_logit_bias(const float* bias) { (void) bias; return {Status::NotImplemented, "this model takes no logit bias"}; }
    /// Draws the token of row `row` of the last decoded window again under `bias` (n_vocab floats): the grammar's mask.
    virtual Result resample_row(int row, const float* bias, int32_t& token) { (void) row; (void) bias; (void) token; return {Status::NotImplemented, "this model cannot draw again"}; }
    /// The rows a decode window may hold; 1 when the session drafts nothing.
    virtual int max_window() const { return 1; }
    /// The prompt's last rows the first decode window may hold, the last prompt token among them. 1: every row before
    /// that token goes through prefill_chunk.
    virtual int prompt_tail_rows() const { return 1; }
    /// Whether the first decode window may end with a guess of the reply's first token (DecodeRequest::guess), one of
    /// its prompt_tail_rows(): a right guess gives the reply's second token in the prompt's own pass.
    virtual bool takes_guess() const { return false; }
    /// Whether a decode window may be rows read ahead of the next prompt (DecodeRequest::ahead), up to prompt_tail_rows().
    virtual bool reads_ahead() const { return false; }
    /// Whether the conversation can go on at `p`: the session's own position, or one inside the rows a guess or a read
    /// ahead left droppable.
    virtual bool goes_back_to(int64_t p) const { (void) p; return false; }
    /// Whether the engine may fill a window with prompt-lookup drafts (CommonOptions::suffix_draft) in place of the
    /// drafter's: any window's rows are verified the same way, so only speed changes.
    virtual bool copy_drafts() const { return false; }
    /// Starts `n` drafts (at most max_window() - 1) after `anchor`, the token at position `pos`. The rows of the last window
    /// before `pos` were accepted.
    virtual Result draft_begin(int32_t anchor, int64_t pos, int n) { (void) anchor; (void) pos; (void) n; return {Status::NotImplemented, "this model has no drafter"}; }
    /// draft_begin for `count` sessions of this model (peers[i] after anchors[i] at pos[i], n[i] drafts), in one pass where
    /// the model can; each session's draft_end then reads its own.  The default starts each in turn.
    virtual Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
        for (int i = 0; i < count; ++i)
            if (Result r = peers[i]->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
        return {};
    }
    /// Whether the drafts draft_end last read are draws from the drafter's own distribution, which a window keeps by
    /// speculative sampling (DecodeRequest::drawn_drafts), and not its best guesses. The tokens then have the model's
    /// distribution only where no draw is left untested because of its own value or of a draw after it: a caller sizes
    /// such a window a draft at a time and chooses nothing else by the draws.
    virtual bool drafts_drawn() const { return false; }
    /// The block draft_end last read as a tree of drafts, where the drafter leaves one: at most `max_n` drafts in an order
    /// whose every prefix is a tree, draft i following draft parent[i] (-1: the token the block follows), with its chance
    /// of being the pick after that one. Returns their count, 0 without a tree. A window of its first drafts asks for
    /// DecodeRequest::tree_accepted.
    virtual int draft_tree(int32_t* ids, int32_t* parent, float* chance, int max_n) { (void) ids; (void) parent; (void) chance; (void) max_n; return 0; }
    /// Whether draft `j` (from 0) of `n` can be in the next window, from the chances of drafts 0..j (the later ones not
    /// known yet).
    using DraftNeed = std::function<bool(const float* chance, int j, int n)>;
    /// The drafts draft_begin started: `n` tokens and each one's estimated chance of acceptance, at most `max_n`. A
    /// session that makes its drafts in turn may stop before the first draft `need` rules out (when set): no window
    /// would verify it, so only its time is at stake.
    virtual Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) { (void) ids; (void) conf; (void) max_n; (void) n; (void) need; return {Status::NotImplemented, "this model has no drafter"}; }
    /// Rows row0..row0+n of the last decoded window: picks[t]'s log probability and the row's `top` likeliest tokens,
    /// kernels::kLogprobStride floats a row to the host `out` (granite/kernels/logprobs.hpp).
    virtual Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) { (void) row0; (void) n; (void) picks; (void) top; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }
    /// The logits of row `row` of the last decoded window (n_vocab floats).
    virtual Result copy_logits(int row, float* out) { (void) row; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }
    /// low: the VRAM the session can give back goes back to the driver; else it is taken again. The slots it holds now,
    /// left at -1 by a session with no cache to lend (it answers ok and SLEEP goes on to the driver). Without this the
    /// model cannot sleep.
    virtual Result set_low_memory(bool low, int64_t& expert_slots) { (void) low; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }
    /// What the session leaves free on the main card from now on (`mib` < 0: the start's reserve), through prompts and
    /// images too; its VRAM use is resized to that now. The slots it holds now.
    virtual Result set_vram_reserve(int64_t mib, int64_t& expert_slots) { (void) mib; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }
    /// The running state at position `pos`: what cannot be rewound. Positional state stays valid below it.  Its size, which
    /// a checkpoint's host buffer takes, and the device regions it lives in (packed in this order into the checkpoint's
    /// bytes, the same list whatever the position) with the stream the session works on: the shared engine copies them
    /// (granite/core/checkpoint_transfer.hpp).  `save`: a checkpoint is about to be taken at `pos`; the session brings its
    /// state to `pos` first, or refuses.
    virtual size_t running_bytes() const { return 0; }
    virtual Result running_state(int64_t pos, bool save, core::RunningState& s) { (void) pos; (void) save; (void) s; return {Status::NotImplemented, "this model keeps no checkpoint"}; }
    /// The regions of running_state() hold a checkpoint's bytes again, `head` (its size as running_state gave it) the host
    /// part saved with them: the session's own record of them follows.
    virtual Result running_restored(int64_t pos, const uint8_t* head) { (void) pos; (void) head; return {}; }
    /// The positional state below `positions`, one entry per layer that holds any, in the store's K/V form: a layer's
    /// `page_size` is the positions behind one of its rows, `cells` its rows times that.  What a conversation parked
    /// out of VRAM takes along; a store cuts it at any position, so restore takes what a cut left.
    virtual size_t cells_bytes(int64_t positions) const { (void) positions; return 0; }
    virtual Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    virtual Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    /// The tokens the session holds from now on, position by position (a restored conversation's).
    virtual Result set_history(const int32_t* tokens, int64_t n) { (void) tokens; (void) n; return {}; }
    /// What `PROBE rates` measures this model's paths with (after prepare).
    virtual Result probe_env(program::ProbeEnv& env) { (void) env; return {Status::NotImplemented, "this model has no probe"}; }
    /// Conversations shorter than this are cheaper to read again than to keep on disk.
    virtual int64_t disk_min_tokens() const { return 8192; }
    /// The routed experts of decode so far: `lookups` the main card or the CPU served, `hits` the main card's share of
    /// those, `offloaded` what a bus copy or another card served, `files` those of `lookups`
    /// read from the file.
    struct ExpertCounts { int64_t hits = 0, lookups = 0, offloaded = 0, files = 0; };
    virtual ExpertCounts expert_counts() const { return {}; }
    /// The experts each GPU holds now (CUDA ordinal, slots, their VRAM bytes; a card with a share of every expert counts
    /// that share of the slots), and whether it holds a copy of every session's KV cache besides the main card;
    /// empty without routed experts.
    struct CardExperts { int device = 0; int64_t slots = 0; uint64_t bytes = 0; bool kv = false; };
    virtual std::vector<CardExperts> experts_by_card() const { return {}; }
    /// The VRAM the session's KV cache takes on its card now; -1 when the session does not say.
    virtual int64_t kv_bytes() const { return -1; }
    /// The server's expert map (core/expert_map.hpp): the sample's pairs of `total`, each one's home (core::ExpertHome) and its
    /// decode lookups since the last call; the first call starts the counting. False without routed experts.
    virtual bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
        (void) total; (void) homes; (void) routed;
        return false;
    }
    /// Facts for the engine's INFO lines once the session is prepared: `key=value` words.
    virtual std::string info_words() const { return {}; }
    /// An elastic KV's ceiling (core/elastic_kv.hpp): the positions the session can back before the expert cache would go below
    /// the slots a prompt chunk needs; -1 without an elastic KV.
    virtual int64_t kv_ceiling() { return -1; }
    /// An encoded picture: `n_rows` embedding rows of the model's width (the encoder's whole block), and its grid of
    /// merged tokens when the model places rows by it (else {0, 0}). Rows with no vision support leave the default.
    virtual Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid) {
        (void) data; (void) bytes; (void) rows; (void) n_rows; (void) grid;
        return {Status::NotImplemented, "this model takes no images"};
    }
    /// For a model whose encoder reads the shared preprocessor's patches (granite/vision/preprocess.hpp and video.hpp):
    /// one picture's [n][768] or one two-frame video group's [n][1536] patch rows, in merge order, of a w x h canvas,
    /// to n / 4 embedding rows.  What lets the server send it video.
    virtual Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
        (void) patches; (void) w; (void) h; (void) rows;
        return {Status::NotImplemented, "this model reads no video"};
    }
    virtual bool reads_patches() const { return false; }
    /// A request's pictures are encoded: the encoder gives its memory back.
    virtual void images_done() {}
    /// Feeds `n_rows` embedding rows (from encode_image) at positions pos.. instead of token embeddings; `grid` as
    /// encode_image gave it.
    virtual Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, ImageGrid grid) {
        (void) rows; (void) n_rows; (void) pos; (void) grid;
        return {Status::NotImplemented, "this model takes no images"};
    }
};

/// A model and its sessions.  Its start runs in three steps (ModelAdapter::start): the model's plan, the one pass that
/// places every byte the plan queued (core::place_start), and the model's attach.
class LoadedModel {
public:
    virtual ~LoadedModel() = default;
    virtual const ModelDesc& desc() const = 0;
    /// The context the loaded model runs with, when it sizes that itself (0: the caller's --max-context stands).
    virtual int64_t context() const { return 0; }
    /// Everything the model will hold is decided and allocated, in the order its sizing depends on (its weights, then what
    /// is sized from the memory left: caches, tiers, prompt stages), and every byte it reads is queued in `reads`; no byte
    /// is placed.  The model makes its req.sessions sessions here, into `sessions`, when what it sizes from the memory left
    /// must see their state; else in attach().
    virtual Result plan(const LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<ModelSession>>& sessions) = 0;
    /// Once every queued byte has landed: the model connects what the reads filled (prompt stages, copies made from the
    /// weights, checks of what was placed) and makes its sessions if plan() did not; they are then ready to run.
    virtual Result attach(const LoadRequest& req, std::vector<std::unique_ptr<ModelSession>>& sessions) = 0;
};

/// A started model and its sessions.
struct Started {
    std::unique_ptr<LoadedModel> model;
    std::vector<std::unique_ptr<ModelSession>> sessions;
};

/// The texts of the model's own tokens in the pack's vocabulary (a name may hold one `*` for a suffix that differs between files): the defaults of --eos-ids, --turn-token, --image-pad-id,
/// and a video group's pad ("" for a model that reads no video).
struct TokenNames {
    std::vector<std::string> eos;
    std::string turn;
    std::string image_pad;
    std::string video_pad;
    /// The role word after `turn` that opens the model's own reply (empty: the turn token opens no reply).
    std::string reply_role;
};

class FlagArgs;

class ModelAdapter {
public:
    virtual ~ModelAdapter() = default;
    /// Architecture name: the pack `meta.arch` and the GGUF `general.architecture`.
    virtual const char* arch() const = 0;
    /// The `general.architecture` of llama.cpp's GGUF of this model when it is another name (find_adapter answers to
    /// it too); null when there is none.
    virtual const char* gguf_arch() const { return nullptr; }
    /// Refuses a file that is not this model; empty string when it is.
    virtual std::string validate(const GgufFile& meta) const = 0;
    /// Geometry from the file's metadata.
    virtual ModelDesc describe(const GgufFile& meta) const = 0;
    /// The model a start runs, before its plan; null for a model with its own start (run()).
    virtual std::unique_ptr<LoadedModel> make_model() const { return nullptr; }
    /// The start: the model's plan, the bytes it queued announced as the start's total and placed in one pass, its attach;
    /// then the load bar ends.
    Result start(const LoadRequest& req, Started& out) const;
    /// The file names under data/profiles the engine ships for the pack `key` ("<arch>-<layers>x<experts>") names; the
    /// start refuses when one is missing. Empty for a pack the engine ships no profile for.
    virtual std::vector<std::string> shipped_profiles(const std::string& /*key*/) const { return {}; }
    virtual std::vector<SideTableSpec> side_tables(const ModelDesc&) const { return {}; }
    virtual TokenizerSpec tokenizer_spec() const = 0;
    /// A model with its own start and serving runs them here to the exit code; nullopt: the shared server runs start()'s sessions.
    virtual std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const {
        (void) o; (void) cards;
        return std::nullopt;
    }
    /// The verify window a start with these flags runs (0: plain decode), once finish_flags() has run.
    virtual int planned_spec(const program::CommonOptions& o) const;
    /// The flags the quality gate starts this model with, space separated.
    virtual const char* quality_flags() const { return ""; }
    /// The model's name as a community benchmark row records it; empty for a model that has none.
    virtual const char* model_name() const { return ""; }
    /// The KV cache format a community benchmark row runs this model with when it takes no int8; empty: its default.
    virtual const char* community_kv() const { return ""; }
    /// The quant label of a community row when the pack's name carries none (its name ends in no format word); empty:
    /// "unknown". A GGUF's label comes from its file name instead (program/community_row.hpp gguf_quant_label).
    virtual const char* community_quant() const { return ""; }
    /// The widest window the gate scores on this model; 0 takes what the request asks.
    virtual int quality_window() const { return 1; }
    /// The cards that may hold experts beside the main one.
    virtual int max_expert_cards() const = 0;
    /// A model with no experts to put on a second card reads long prompts there instead (a one-stage prompt split, not an expert tier).
    virtual bool second_card_reads_prompts() const { return false; }
    /// Such a model with these flags does not fit its main card and splits its layers across the main card and the second
    /// (a layer stage), given the two cards' memory bandwidth; asked once the run's cards are visible, before the load.
    virtual bool second_card_runs_layers(const program::CommonOptions& o, double main_gbps, double peer_gbps) const {
        (void) o; (void) main_gbps; (void) peer_gbps;
        return false;
    }
    /// What the model does with pictures. A start with a picture flag the model has no use for stops (program/cli).
    struct ImageInput {
        bool rows = false;            ///< it reads a picture's embedding rows (--vision-external: granite-vision's)
        bool encoder = false;         ///< it encodes pictures in the engine (--vision)
        bool projector_file = false;  ///< that encoder reads its projector from --mmproj
    };
    virtual ImageInput image_input() const { return {}; }
    virtual TokenNames token_names() const = 0;
    /// The pre-tokenizer's name in the pack's tokenizer.json and its rule. `ignore_merges`: a piece that is itself a
    /// vocabulary entry is that token, not merged from its bytes (Hugging Face BPE's ignore_merges; llama.cpp ties it to
    /// the pre-tokenizer too).
    struct PreTokenizer {
        const char* name = "";
        void (*split)(const char* text, size_t size, std::vector<size_t>& ends) = nullptr;
        bool ignore_merges = false;
    };
    virtual PreTokenizer pretokenizer() const = 0;
    virtual program::grammar::ToolForm tool_form() const = 0;
    /// Where the model's reply holds its thinking, for the grammar guard (the default: a <think> block).
    virtual program::grammar::ReplyForm reply_form() const { return {}; }
    /// The options object of this model: the common flags and its own.
    virtual std::unique_ptr<program::CommonOptions> make_options() const;
    /// Takes a flag outside the common set; false when this model has no such flag. `code`: an exit code for a bad value.
    virtual bool parse_flag(const std::string& name, FlagArgs& args, program::CommonOptions& o, int& code) const {
        (void) name; (void) args; (void) o; (void) code;
        return false;
    }
    /// After the last flag: what the model's flags imply; an exit code when they conflict.
    virtual std::optional<int> finish_flags(program::CommonOptions& o) const { (void) o; return std::nullopt; }
};

/// Registry of adapters by architecture name. Registration is explicit (`models::register_builtin_models()`
/// from the program's main), so linking order never decides what exists.
void register_adapter(std::unique_ptr<ModelAdapter> a);
/// Null when no adapter has that architecture (its own name or its GGUF's).
const ModelAdapter* find_adapter(const std::string& arch);
std::vector<std::string> adapter_names();
/// The most expert cards any registered model takes: a card plan before a model is known.
int max_expert_cards();
/// Why no adapter serves `arch`: a granite model this build left out (what the build holds and the option that adds
/// it), or an architecture granite does not have.
std::string unavailable_architecture(const std::string& arch);
/// The adapter for a file's `general.architecture`, or null with `err` set.
const ModelAdapter* adapter_for(const GgufFile& meta, std::string& err);
/// Replaces the old architecture guard: empty when the file belongs to a registered model and validates.
std::string check_architecture(const GgufFile& meta);

}  // namespace granite::model
