// src/program/serve/request.hpp - one request's state and the phases every model shares.
#pragma once

#include "state.hpp"

namespace granite::program::serve {

class Request {
public:
    explicit Request(Runtime& runtime) : runtime_(runtime) {}
    virtual ~Request() = default;
    Flow execute();

protected:
    Runtime& runtime_;
    using BSlot = Runtime::BSlot;
    bool geni{};
    char* endp{};
    long long max_new{};
    float req_temperature{};
    float req_top_p{};
    int req_top_k{};
    unsigned long long req_seed{};
    bool req_seed_given{};
    float req_min_p{};
    float req_penalty_repeat{};
    float req_penalty_freq{};
    float req_penalty_present{};
    int req_penalty_last_n{};
    std::string req_bias_text{};   // logit_bias=id:value,...: added to the verifier's logits (see ver.set_logit_bias)
    bool req_bias_present{};
    int64_t req_gprompt{};
    std::string req_grammar_text{};   // grammar=<compact ASCII JSON, spaces as \u0020>: the request's grammar (--grammar on)
    float req_relax{};
    int req_ppl{};
    int req_ppl_t{};
    long long req_score{};
    int req_score_top{};
    int req_clip{};
    /// edit=off|turn|N: where the reading with the model's residual edit starts (`edit_from`). Empty: the whole prompt.
    std::string req_edit{};
    /// turn=N: the token that opens the exchange this request belongs to (the last message of the user, and what followed
    /// it); -1: not named. The read stops there with a checkpoint, which stays while the exchange goes on.
    int64_t turn_from{};
    int64_t edit_from{};   ///< the prompt's first token read with the edit, and every one after it; -1: none
    int req_opening{};    // opening=ID: the token the reply most likely starts with (-1: none)
    /// ahead=E,U[,C,R]: how the next prompt most likely goes on after this reply - the reply's end token E, then the
    /// token U that opens a user turn, or R after a reply that holds the token C (a call and its result). Empty: unknown.
    std::vector<int32_t> req_ahead{};
    int req_logprobs{};   // logprobs=K: a P line ahead of every sent pick, with the K likeliest tokens (-1: off)
    std::vector<float> req_bias{};
    std::string emb_path{};
    std::vector<int64_t> ids{};
    std::string pe{};
    bool ids_ok{};
    bool from_text{};
    int64_t n{};
    std::unique_ptr<granite::program::grammar::Guard> gguard{};
    bool grammar_dead{};   // the grammar allowed no token: the reply ends as an error
    int64_t grammar_resamples{};
    granite::program::PplGate* ppl{};
    std::vector<int32_t> ids32{};
    Clock::time_point r0{};
    int slot_b{};
    bool in_slot{};
    bool solo_req{};
    using SoloBook = Runtime::SoloBook;
    SoloBook solo_book{};
    int64_t resume{};
    bool from_live{};
    int own_slot{};
    granite::core::ConversationCache::Match parked{};
    std::optional<granite::core::SavedConversation> incoming{};
    int64_t in_tokens{};
    bool in_live{};
    granite::core::ConversationStore::Match on_disk{};
    bool from_disk{};
    Clock::time_point restore_t0{};
    int64_t read_from{};

    // per-request sampling (greedy when temperature is absent)
    granite::kernels::SamplerParams req_sp{};
    bool cancelled{};
    std::vector<int32_t> window{};
    std::vector<int32_t> outv{};
    bool first_window{};
    bool guessed{};   // the window ends with a guess of the reply's first token (req_opening)
    int hist_n{};
    int64_t p{};
    int32_t x{};
    // what the session holds once this request is done: the prompt read so far, then every committed token
    std::vector<int32_t> consumed{};
    const char* finish{};
    int64_t produced_n{};
    int64_t draft_offered{};
    int64_t draft_accepted{};
    int64_t windows{};   ///< the decode windows this run took, for DONE (the server's tokens per window)
    double decode_ms{};
    Clock::time_point d0{};
    int64_t fresh{};
    int64_t read_n{};
    bool ram_out{};
    // "12288 of 98179" when cancelled mid-read, the rate from what was read
    char read_txt[64]{};
    /// DONE's tier fields.
    struct DoneCounts { int64_t hits = 0, lookups = 0, ram_blobs = 0, file_blobs = 0; double file_mb = 0; int64_t offloaded = 0; };
    int64_t turn_at{};
    int64_t root_at{};
    int64_t media_at{};
    int64_t hold_at{};   ///< where the live conversation goes on, when the request's exchange starts there or later
    /// Whether the read takes a conversation checkpoint at `to`: the root, the end of the last picture, `hold_at`, the
    /// turn. Not where the edit starts: what comes before it is read again in the parts it was read in without the edit.
    bool part_checkpoint(int64_t to) const { return to == turn_at || to == root_at || to == media_at || to == hold_at; }
    int64_t at{};
    int64_t fold_p0{};
    double prompt_ms{};
    bool starts_with(const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs);
    /// The prompt, with the ids a held conversation wrote standing for the tokens that spell the same bytes.
    /// Whether held ids may stand for the prompt tokens that spell the same bytes (respell_prompt).
    bool respells() const { return !geni && runtime_.req_imgs.empty() && runtime_.text_tokenizer_note.empty(); }
    void respell_prompt();
    void settle_ahead();
    Flow restore();
    Flow parse();
    Flow prepare_prompt();
    virtual Flow prepare_image() = 0;
    /// `ppl=K`: opens chunk K of the gate's base, with at most `most_rows` scored per window.
    Flow begin_quality_gate(const std::string& base, const std::string& out, int most_rows);
    Flow read_prompt();
    virtual Flow decode() = 0;
    Flow complete();
    template <class B> Flow decode_loop(B& b);
    // ---- the end of a request
    virtual DoneCounts done_counts() { return {}; }
    virtual void slot_set_sampling(int) {}
    virtual void slot_init(BSlot&) {}
    virtual void slot_unbind() {}
    /// The solo session and its bookkeeping again, after a request that ran in another slot.
    void leave_slot();
    virtual void report_request(const DoneCounts&) {}
    /// Reads `rows`, a guess of how the next prompt goes on at `at`, where the model can: whether they were read.
    virtual bool read_ahead(const std::vector<int32_t>& rows, int64_t at) { (void) rows; (void) at; return false; }
    /// The rows a read ahead may hold (0: the model reads none).
    virtual int ahead_rows() const { return 0; }
    /// Whether the model's session can go on at `p` (ModelSession::goes_back_to).
    virtual bool goes_back_to(int64_t p) const { (void) p; return false; }
    void after_reply();
    /// The decode's expert cache line; the server's Experts panel shows the same counts from DONE.
    void report_expert_counts(const DoneCounts& dc) const;
    // ---- reading the prompt, per part.  read_to: Flow::quit when a stop ended the read.
    virtual Flow set_sampling() = 0;
    /// Whether the rows read from now on take the model's edit.
    virtual Flow set_edit(bool on) = 0;
    virtual Flow read_to(int64_t to) = 0;
    /// The prompt's last rows the first window may hold with the last prompt token (ModelSession::prompt_tail_rows),
    /// less the row of a guess of the reply's first token.
    virtual int tail_rows() const { return 1; }
    /// A template whose turn token opens the user's turn: the turn's checkpoint sits before the prompt's last token.
    virtual bool turn_checkpoint_at_last_token() const { return false; }
    // ---- restoring a conversation: what it does to the model's sessions.  Per request.
    virtual bool checkpoint_mount(const ConvCheckpoint& c) = 0;
    virtual void slot_bind() {}
    virtual Flow restore_image() { return Flow::proceed; }
    virtual void adopt_checkpoints() {}
};

}  // namespace granite::program::serve
