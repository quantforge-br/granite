// src/program/serve/state.hpp - the server's state every model shares, and what a model answers.
#pragma once

#include "../cli/tokens.hpp"
#include "console_stats.hpp"
#include "granite/core/checkpoint_transfer.hpp"
#include "granite/core/conversation_cache.hpp"
#include "granite/core/conversation_memory.hpp"
#include "granite/core/conversation_store.hpp"
#include "granite/core/device.hpp"
#include "granite/core/logit_bias.hpp"
#include "granite/core/model_file.hpp"
#include "granite/core/progress.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/log.hpp"
#include "granite/model/adapter.hpp"
#include "granite/platform/file.hpp"
#include "granite/platform/memory.hpp"
#include "granite/platform/process.hpp"
#include "granite/platform/system.hpp"
#include "granite/program/conv_cache.hpp"
#include "granite/program/grammar/guard.hpp"
#include "granite/program/options.hpp"
#include "granite/program/ppl_gate.hpp"
#include "granite/program/tokenizer.hpp"
#include "granite/spec/draft_policy.hpp"
#include "granite/spec/suffix_drafter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <thread>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace granite::program::serve {

namespace cli = granite::program::cli;
using Clock = std::chrono::steady_clock;
using ImgKey = granite::core::ConversationImageKey;
using ConvCheckpoint = granite::core::ConversationCheckpoint;

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull);
std::string stage_text();
void stall_report(std::FILE* f, uint64_t layers_during);

enum class Flow { proceed, next, quit, error };

// The free VRAM kept for what is allocated after loading (lazily loaded kernels, graphs, a streaming state's residency
// map).
inline constexpr int kVramFloorMib = 128;

// The server's state every model shares: its input, its requests' conversation chain, its slots.
class Runtime {
public:
    Runtime(granite::program::CommonOptions& options, granite::core::ModelFile& file, std::string& error, const int64_t& vocab,
            std::optional<granite::program::grammar::PackVocab>& vocab_tables)
        : o(options), model_file(file), err(error), n_vocab(vocab), grammar_vocab(vocab_tables) {}
    // the stdin reader thread uses this object's state: it ends before the object does
    virtual ~Runtime() {
        reader_stop_.store(true);
        if (reader_.joinable()) reader_.join();
    }
    int execute();
    Flow dispatch();
    int run_requests();
    int shutdown();
    int init_protocol();
    int announce();
    // ---- start and end
    virtual int init_before_input() = 0;
    virtual int init_after_input() = 0;
    virtual void print_info() = 0;   // the INFO line
    /// The pack's tokenizer rule, set before the input starts.
    granite::model::ModelAdapter::PreTokenizer pre_{};
    static constexpr int kPenaltyWindowCap = granite::model::kMostHistory;
    // ---- what a model answers: one call per batch window at most, the rest per command or per request
    virtual bool next_batch_window() = 0;
    virtual bool vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply = nullptr) = 0;
    virtual void sleep_command(bool down, std::string& e) = 0;
    virtual Flow run_request() = 0;
    virtual bool capture_admit(uint64_t need, uint64_t floor) = 0;
    virtual bool park_current(size_t held, int64_t kept) = 0;
    /// Waits for the checkpoint save still on its way to the host, if any; a save that failed drops its checkpoint.  Every
    /// reader of a checkpoint's bytes (a restore, a copy, a park) calls it first.
    void ckd_finish();
    /// The bytes of the checkpoint whose save is in flight on either card (null: none).
    const void* ckd_pending() const;
    /// Writes the `CONV` line with the RAM tier's figures (a restore adds the tokens it returned and its ms), for
    /// every model after it parks or restores a conversation.
    void report_conversations(long long restored = -1, double restored_ms = 0);
    /// Once per drop below the RAM guard's floor, between steps: the parked conversations leave RAM (to the disk tier
    /// when it is on and holds no copy of them yet, the others are dropped), the checkpoint blocks kept for reuse are
    /// freed and the heap's free pages return to the OS. The checkpoints stay: a request may already resume from one.
    void shed_if_low();
    /// From READY on the RAM guard watches MemAvailable against the reserve (--ram-reserve-mib); with 0 it never
    /// starts. The disk tier keeps a GiB above that floor either way.
    void start_guard();
    virtual bool slot0_solo() const = 0;   // slot 0 of the batch windows is the solo session
    virtual void enc_command(const std::string& cmd) = 0;
    virtual size_t spill_to_disk(bool at_exit, size_t limit) = 0;
    // ---- the console's figures (console_stats.hpp), once the server sends STATS
    ConsoleStats stats{};
    /// The model's expert counts so far (none for a dense model).
    virtual LookupCounts lookup_counts() { return {}; }
    /// The expert map's sample: the pairs of all, each one's home and its lookups since the last call. False for a model
    /// without routed experts. The first call starts the counting.
    virtual bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
        (void) total; (void) homes; (void) routed;
        return false;
    }
    /// Per card (CUDA ordinal): the experts it holds and the VRAM their slots take, the KV cache's VRAM (-1: not known), and
    /// the host-to-device bandwidth as the start measured it (0: not measured). Sent as
    /// `INFO cards=<bus id>/<expert slots>/<GB/s or ->/<expert MiB>/<KV MiB or ->;...` whenever it changes.
    struct CardFacts {
        int device = 0;
        int64_t expert_slots = 0;
        double h2d_gbps = 0;
        uint64_t expert_bytes = 0;
        int64_t kv_bytes = -1;
    };
    virtual std::vector<CardFacts> card_facts() { return {}; }
    std::string cards_sent_{};
    /// A decode window of `slot` (see ConsoleStats::window); around a window or a batch round, its lookups.
    void stats_window(int slot, int offered, int accepted, int tokens) {
        if (stats.on) stats.window(slot, offered, accepted, tokens);
    }
    void stats_lookups_begin() { if (stats.on) stats.lookups_begin(lookup_counts()); }
    void stats_lookups_end() { if (stats.on) stats.lookups_end(lookup_counts()); }
    /// Writes the XSLOT and XMAP lines when due (`force`: now, as a request ends).
    void stats_tick(bool force = false);
    granite::program::CommonOptions& o;
    granite::core::ModelFile& model_file;
    std::string& err;
    const int64_t& n_vocab;
    std::optional<granite::program::grammar::PackVocab>& grammar_vocab;
    // ---- the conversation cache (see ConvCheckpoint).  `live` is what the session holds right now: the tokens it
    // has consumed, so a request that starts with exactly them continues without any copy.  `checks` are the saved
    // points; every one of them is a prefix of `live` (the loop drops the rest), so they form a chain - the radix
    // cache's tree collapsed onto the one branch of history whose cells the session holds.  The chain's root is the
    // deepest point every request so far shared (the end of the system prompt, in practice); the retention policy
    // pins it and rotates the rest LRU (conv_cache.hpp), so a new chat that shares that prefix mounts through it
    // instead of reading it again.
    std::vector<int32_t> live{};
    /// The last tokens of `live` that were read ahead of the next prompt (Request::after_reply): a guess the next
    /// request settles.
    int64_t ahead{};
    std::vector<ImgKey> live_imgs{};
    std::vector<ImgKey> req_imgs{};
    bool live_ok{};
    std::vector<ConvCheckpoint> checks{};
    /// The checkpoint save in flight (see ckd_finish).  Declared after `checks`: its wait runs before their bytes are freed.
    granite::core::CheckpointDeferral ckd{};
    /// A model split across two cards: the second card's part of that save, on its device.
    granite::core::CheckpointDeferral ckd_peer{};
    int ckd_peer_dev = -1;
    /// A checkpoint of `to` tokens already in the chain is used again (and keeps the higher `source`): true.
    bool touch_check(int64_t to, ConvCheckpoint::Source source);
    /// Adds a checkpoint to the chain; the least recently used one goes first past --prompt-cache.
    void keep_check(ConvCheckpoint&& c);
    uint64_t check_clock{};
    /// `live` and `checks` were read with the model's residual edit from this token on (-1: without it): what a request
    /// with another start may go on from is only what comes before both (core::same_reading).
    int64_t edit_from = -1;
    /// The start of the exchange the last request belongs to, when it named one (-1: none): the last checkpoint before it
    /// stays in the chain, for a reading of the exchange with the edit or, later, without it.
    int64_t turn_from = -1;
    bool edited{};          ///< the model has a residual edit loaded
    bool switches_edit{};   ///< and a request may leave it off, or start it inside its prompt
    std::optional<granite::core::ConversationCache> conversations;
    // the disk tier under it (--conversation-cache-dir): what leaves the session or the RAM cache is written there,
    // and a prompt that starts with a stored conversation reads it back, after a restart too
    granite::core::ConversationStore disk{};
    virtual int64_t disk_min_tokens() const = 0;
    static constexpr int64_t kDiskStaleTokens = 4096;   // a stored copy this close to the chain's end is kept
    static constexpr uint64_t kDiskQueueCap = 4ull << 30;   // images waiting for the writer, in RAM
    uint64_t disk_floor{};
    bool disk_has(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, int64_t from);
    int64_t pp_total{};
    int64_t pp_from{};
    int64_t pp_next_check{};
    int64_t pp_part_ckpt{};
    int64_t pp_reached{};
    Clock::time_point pp_t0{};
    // why the last checkpoint_at failed - a failed device sync is the GPU itself, not the checkpoint, and the error
    // says so
    std::string ckpt_why{};
    // GENT: the request text arrives as bytes and the reader thread turns it into ids, from the pack's tokenizer tables
    granite::program::Tokenizer text_tokenizer{};
    std::string text_tokenizer_note{};
    /// The raw bytes a token stands for; empty when the pack's tokenizer tables are not loaded or the id has none.
    std::string_view token_bytes(int32_t id) const {
        return !text_tokenizer_note.empty() || id < 0 || (size_t) id >= text_tokenizer.vocab_size()
                   ? std::string_view() : std::string_view(text_tokenizer.token_bytes(id));
    }
    std::mutex gent_mu{};
    std::map<uint64_t, std::vector<int32_t>> gent_ids{};   // tokenized prompts waiting for their request line, by sequence
    uint64_t gent_seq{};
    // ---- --batch: a prompt the server sends once (`PROMPT`: text the engine tokenizes, `PROMPTI`: ids) and then names by
    // handle (`#<handle>[+<id>,...]` where a GEN line has its ids), so a request that runs in several engine runs or
    // waits for a slot does not send or tokenize it again.  The input thread takes it in and answers `PROMPT <handle>
    // <n>` at once, even while a request runs; `PMATCH <handle>` then says what each idle slot holds of it.  Guarded by gent_mu.
    struct HeldPrompt {
        std::vector<int32_t> ids;
        bool media = false;   ///< its pictures are placed by the request that reads it: a held conversation meets it only as an exact prefix
    };
    std::map<uint64_t, HeldPrompt> prompts{};
    static constexpr size_t kPromptsMax = 64;
    /// The tokens an idle slot's conversation holds for its next turn; null when it holds none (or is decoding).
    const std::vector<int32_t>* idle_ids(int b) const;
    struct SlotMeet {
        int64_t match = 0;   ///< the tokens of the prompt the slot's conversation continues (another conversation sharing a head: 0)
        int64_t held = 0;    ///< the tokens it holds
    };
    std::vector<SlotMeet> slot_meets(const std::vector<int32_t>& prompt, bool media) const;
    /// Holds a prompt and returns its handle.
    uint64_t hold_prompt(HeldPrompt&& p);
    /// PROMPTI [img] <id,id,...>, from the input thread: held and answered.
    void take_prompt_ids(const std::string& line);
    /// PMATCH <handle> | PFREE <handle>, from the main loop.
    void prompt_command(const std::string& line);
    // ---- ASK ids=<id,...> letters=<id,...>: between two windows of a reply, the model reads the question the server
    // asks about the answer it has opened and names one of `letters` (`LETTER <id> <ms>`, or `ASK ERR <why>`).  The
    // state goes back to where it stood and the reply goes on as if nothing had been asked.  The reader thread takes
    // the line in; the request serves it at its next window, once.
    struct Asked {
        std::vector<int32_t> ids, letters;
        int64_t tag = 0;    ///< the client's own number for this question, given back with its answer
        int64_t of = 0;     ///< the request it was asked of: `reads` when its line came in
    };
    std::mutex ask_mu{};
    Asked asked{};
    std::atomic<bool> ask_req{};
    /// Requests read from the input (the reader thread) and the one the command loop is on (take_line).  A question
    /// belongs to the request that was the last one read when its line came in, so a reply is never asked of another's.
    std::atomic<int64_t> reads{};
    int64_t runs = 0;
    /// What a waiting question is to the request now running.
    enum class AskWhen { none, mine, older, later };
    /// The pick no window of the last reply read, for a question asked after its DONE; -1 when the reply ended on an
    /// end token, whose own mark the question's rows open with.
    int32_t ask_tail = -1;
    /// Where that reply ended, which is where the session stands; -1 when no reply is there to ask about.
    int64_t ask_pos = -1;
    /// ASK, from the reader thread: held and answered at the next window, or between requests (the "ASK" line it
    /// leaves behind wakes the command loop).
    void take_ask_line(const std::string& line);
    /// ASK between requests: the question is read where the last reply ended.
    virtual void ask_after_reply() {
        Asked q;
        if (take_ask(q, runs) == AskWhen::none) return;
        std::printf("ASK ERR %lld this engine answers no question about a reply\n", (long long) q.tag);
        std::fflush(stdout);
    }
    /// What the waiting question is to request `serial`, and the question itself.  `mine` and `older` move it out and
    /// clear the flag; `later` leaves it waiting for the request it was asked of.
    AskWhen take_ask(Asked& out, int64_t serial);
    /// The last request a STOP was for: the last one read when the line came in, as for a question. One that arrives
    /// between requests is for the one that ended, and one that arrives before its request begins waits for it.
    std::atomic<int64_t> stop_of{-1};
    std::atomic<bool> stdin_lost{};
    /// Whether the client gave up the request now running, or is gone.
    bool stopped() const { return stop_of.load() == runs || stdin_lost.load(); }
    std::thread reader_{};
    std::atomic<bool> reader_stop_{};
    std::mutex in_mu{};
    std::condition_variable in_cv{};
    /// A line waiting, with the number of the request it came in with: the reader counts the requests it reads, so a
    /// question is answered of the very reply its client was reading, whatever the engine made of the lines between.
    struct InLine {
        std::string text;
        int64_t of = 0;
    };
    std::deque<InLine> in_lines{};
    /// Takes the front line, and with it the request it belongs to: in_mu is held.  A new request begins here, even one
    /// that is refused before it reads anything, so no question of it finds the reply before it still in place.
    std::string take_line() {
        InLine line = std::move(in_lines.front());
        in_lines.pop_front();
        if (line.of != runs) {
            runs = line.of;
            ask_pos = -1;
        }
        return std::move(line.text);
    }
    bool in_eof{};
    std::atomic<bool> ram_stop{};
    uint64_t guard_floor{};
    uint64_t ready_avail{};
    uint64_t ready_rss{};
    uint64_t shed_drop{};
    std::string line{};
    // ---- --batch: the slots of the batch windows
    struct BSlot {
        bool active = false, stop = false;
        int32_t x = 0;                 ///< the token the next window feeds (not yet in the slot's state)
        int64_t p = 0;                 ///< its position
        int64_t produced = 0, max_new = 0;
        Clock::time_point t0;
        // the slot's own conversation cache: the tokens its sessions hold (the prompt, then every token a window
        // fed).  Kept when the request ends (`cached`), so the next turn of that conversation continues from it
        // instead of reading its history again.
        std::vector<int32_t> ids;
        bool cached = false;           ///< idle, and its sessions still hold `ids`
        int64_t edit_from = -1;        ///< the first of `ids` read with the model's edit; -1: none
        std::vector<ImgKey> imgs;      ///< the pictures in `ids`: a later request reuses them only with the same ones
        // the checkpoint its prompt read took at the last turn boundary (the history before the new turn's header): a
        // client's next turn renders the history again without this reply's thinking, so it matches the slot's
        // tokens only up to there - the slot's K/V up to it plus this state continue from it
        std::vector<ConvCheckpoint> checks;
        // the request's grammar (the batch windows' form of the solo loop's `gguard`): the window's kept picks are
        // scanned, the first refused one is resampled under the mask, and the segment ends there
        std::unique_ptr<granite::program::grammar::Guard> guard;
        int lp_top = -1;   ///< the request's logprobs=K: a BP line ahead of the BT line for every kept pick (-1: off)
        // the drafter's side of the slot: the drafts and their probabilities for the slot's next window, the request's
        // prompt-lookup history and its last proposal
        int32_t dr[granite::spec::DraftPolicy::kMaxT] = {};
        float dprob[granite::spec::DraftPolicy::kMaxT] = {};
        int n_dr = 0;
        std::unique_ptr<granite::spec::SuffixDrafter> sfx;
        int32_t sbuf[granite::spec::DraftPolicy::kMaxT] = {};
        int pen_n = 0;                 ///< the request's penalty window (penalty_last_n; 0: no penalties)
        int64_t windows = 0;   ///< the request's windows in this slot, for BDONE
        int64_t drafts_accepted = 0, drafts_offered = 0;   ///< the request's draft tokens, for BDONE
    };
    std::vector<BSlot> bs{};
    /// the solo session's conversation while a request works in another slot (that request's, moved out of `live`)
    struct SoloBook {
        std::vector<int32_t> live;
        std::vector<ImgKey> live_imgs;
        bool live_ok = false;
        int64_t edit_from = -1;
        std::vector<ConvCheckpoint> checks;
    };
    int admit_slot{};
    int solo_slot{};
    long long admit_max_new{};
    std::vector<ImgKey> imgs_below(const std::vector<ImgKey>& all, int64_t L);
    bool next_line(std::string& out);
    std::vector<int64_t> cur{};
    int next_line_within(std::string& out, int ms);
    bool halted();
    bool batch_on();
    bool try_next_line(std::string& out);
};

}  // namespace granite::program::serve
