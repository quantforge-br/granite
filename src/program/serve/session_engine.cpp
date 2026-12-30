// src/program/serve/session_engine.cpp - the shared server over a model's ModelSession: one token per window.
#include "session_engine.hpp"

#include "batch_plan.hpp"
#include "decode_loop.hpp"
#include "prompt_parts.hpp"
#include "granite/core/diag.hpp"
#include "granite/core/device.hpp"
#include "granite/core/on_device.hpp"
#include "granite/program/community_row.hpp"
#include "granite/program/conv_cache.hpp"
#include "granite/protocol.hpp"
#include "granite/spec/draft_policy.hpp"
#include "granite/vision/ffmpeg_api.hpp"
#include "granite/vision/video.hpp"

#include <array>
#include <iterator>
#include <sstream>

namespace granite::program::serve {

namespace {

constexpr int32_t kEmbeddingsMagic = 0x31455653;

class SessionRuntime;
struct SlotWin;

/// The drafts to ask for the next window: up to one more than the window just verified used (at least 2), so a chained
/// drafter's long window grows a row at a time where its drafts pay.  A block drafter makes its whole block in one pass and
/// offers every draft of it; the drafts read back are as many as the session made.
int drafts_ahead(int T, int most) { return std::clamp(std::max(T, 2), 1, most - 1); }

/// A picture's (or a video group's) embedding rows, placed at prompt position `at`, and its grid.
struct Block {
    int64_t at = 0;
    std::vector<float> rows;
    int n_rows = 0;
    granite::model::ImageGrid grid;
};

class SessionRuntime final : public Runtime {
public:
    SessionRuntime(CommonOptions& options, granite::core::ModelFile& file, std::string& error, granite::model::Started& started)
        : Runtime(options, file, error, started.model->desc().n_vocab, vocab_), model_(*started.model),
          sessions_(std::move(started.sessions)) {}

    int init_before_input() override {
        if (sessions_.size() != (size_t) std::max(o.batch, 1)) {   // the start makes one per slot
            granite::log::error("granite serve", "the model has %zu sessions for %d slots", sessions_.size(), std::max(o.batch, 1));
            return 1;
        }
        // a model that keeps no running state has no checkpoint to resume from: every prompt is read from the start
        if (o.prompt_cache > 0 && session().running_bytes() == 0) {
            granite::log::info("granite serve", "prompt cache off: the model keeps no running state");
            o.prompt_cache = 0;
        }
        // and one whose session gives no cells has no conversation to park
        if ((o.conversation_cache_mib > 0 || o.conversation_cache_disk_mib > 0) && session().cells_bytes(1) == 0) {
            granite::log::warn("granite serve", "conversation cache off: this model parks no conversation");
            o.conversation_cache_mib = o.conversation_cache_disk_mib = 0;
        }
        // one policy for the solo windows and one for the batch windows, whose rounds cost differently
        policy.emplace(session().max_window());
        bpolicy.emplace(session().max_window());
        if (lookup_on()) sfx.emplace(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        if (o.batch > 0) {
            bs.resize((size_t) o.batch);
            slot_sampling_.resize((size_t) o.batch);
        }
        conversations.emplace((size_t) o.conversation_cache_mib << 20, (size_t) o.conversation_cache_slots);
        edited = session().edit_identity() != 0;
        switches_edit = edited && o.batch == 0 && session().switches_edit();   // slots share their windows
        if (o.conversation_cache_disk_mib > 0) {
            const auto t0 = Clock::now();
            const std::string text = "granite conversation state " + model_.desc().arch + " vision_in_engine " +
                                     (o.vision_in_engine ? "1" : "0") + " edit " + std::to_string(session().edit_identity());
            const uint64_t identity = granite::core::conversation_store_hash_file(
                o.model, granite::core::conversation_store_hash(text.data(), text.size(), 1));
            std::string de;
            if (o.prompt_cache <= 0) {
                granite::log::warn("granite serve", "conversation cache on disk off: --prompt-cache 0");
            } else if (!disk.open(o.conversation_cache_dir, identity, (uint64_t) o.conversation_cache_disk_mib << 20, de)) {
                granite::log::warn("granite serve", "conversation cache on disk off: %s", de.c_str());
            } else {
                conversations->set_spill(true);
                const auto st = disk.stats();
                granite::log::info("granite serve", "conversation cache on disk: %s, %zu conversations of this model "
                                  "(%.2f GiB), budget %lld MiB, indexed in %.0f ms", o.conversation_cache_dir.c_str(),
                                  st.files, (double) st.bytes / 1073741824.0, (long long) o.conversation_cache_disk_mib,
                                  std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        }
        if (o.grammar) {   // the token texts the grammar walks, read from the pack's tokenizer files
            std::vector<uint8_t> vj, tj;
            std::string gerr;
            granite::program::grammar::PackVocab pv;
            std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
            if (!model_file.read("tokenizer/vocab.json", vj, gerr) || !model_file.read("tokenizer/token_type.json", tj, gerr) ||
                !granite::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                           std::string_view((const char*) tj.data(), tj.size()),
                                                           (size_t) n_vocab, ends, pv, gerr)) {
                granite::log::error("granite serve", "--grammar on: %s", gerr.c_str());
                return 2;
            }
            vocab_ = std::move(pv);
        }
        return 0;
    }
    // the file's quantization label and the PCI bus ids of the cards this engine computes on, primary first: what a
    // benchmark row records
    std::string identity_words() const {
        std::string ids;
        for (int d : granite::program::engine_gpu_order(o.peer_device, o.peer_devices, {})) {
            std::string bus;
            if (granite::core::device_pci_bus_id(d, bus)) ids += (ids.empty() ? "" : ",") + bus;
        }
        const auto text = [](const granite::core::Json* j) { return j != nullptr && j->is_string() ? j->s : std::string(); };
        std::string quant;
        if (model_file.gguf()) {   // a GGUF's label is in its file name
            const granite::core::Json* kv = model_file.meta().get("gguf_kv");
            quant = granite::program::gguf_quant_label(model_file.path(), text(kv != nullptr ? kv->get("general.basename") : nullptr));
        } else {
            const granite::core::Json* experts = model_file.meta().get("routed_experts");
            quant = granite::program::pack_quant_label(text(model_file.meta().get("name")),
                                                       text(experts != nullptr ? experts->get("main") : nullptr));
            if (quant == "unknown" && !o.community_quant.empty()) quant = o.community_quant;   // the model names it when the pack's name does not
        }
        return "quant=" + quant + " gpus=" + ids + " ";
    }
    int init_after_input() override {
        reserve_checkpoints();
        start_guard();
        // whether the in-engine encoder reads video: FFmpeg found, for a model that reads the shared patches
        if (o.vision_in_engine && sessions_[0]->reads_patches()) std::printf("%s\n", granite::vision::video_line().c_str());
        std::printf("INFO %s\n", (identity_words() + sessions_[0]->info_words()).c_str());
        std::printf("READY %lld stop\n", (long long) o.max_context);
        std::fflush(stdout);
        return 0;
    }
    void print_info() override {
        const std::string slots = o.batch > 0 ? " batch_slots=" + std::to_string(o.batch) + " slot_cache=" +
                                                    std::to_string(o.prompt_cache > 0 ? 1 : 0) + " slot0_solo=1 solo_any_slot=1"
                                              : std::string();
        std::printf("INFO logit_bias=%lld context=%lld spec=%d mtp_max=0 lookup=0%s%s engine=" GRANITE_VERSION "\n",
                    (long long) n_vocab, (long long) o.max_context, o.spec, slots.c_str(),
                    !edited ? "" : switches_edit ? " edit=switch" : " edit=fixed");
    }
    bool next_batch_window() override;
    void slot_window_begin(int b, SlotWin& w, int limit);
    bool slot_window_finish(int b, SlotWin& w);
    bool slot_window_accept(int b, SlotWin& w);
    bool slot_window_end(int b, SlotWin& w);
    // VRAM <mib>: the session leaves that much free from now on; VRAM alone: the start's reserve.  One reply line.
    bool vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) override {
        char* end = nullptr;
        const long long reserve = cmd.size() > 4 ? std::strtoll(cmd.c_str() + 4, &end, 10) : -1;
        if (cmd.size() > 4 && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
        int64_t slots = 0;
        if (const granite::model::Result r = session().set_vram_reserve(reserve, slots); !r.ok()) {
            e = r.message;
            return false;
        }
        return memory_reply(reserve, slots, reply);
    }
    void sleep_command(bool down, std::string& e) override {
        std::string reply;
        int64_t slots = -1;
        if (const granite::model::Result r = session().set_low_memory(down, slots); !r.ok()) {
            e = r.message;
            return;
        }
        memory_reply(-1, slots, &reply);
        std::fputs(reply.c_str(), stdout);
    }
    Flow run_request() override;
    void enc_command(const std::string& cmd) override;
    // The conversations the engine holds go to the disk tier when no stored copy reaches them: the RAM tier's at exit,
    // the solo session's and every idle slot's.
    int64_t disk_min_tokens() const override { return sessions_[0]->disk_min_tokens(); }
    size_t spill_to_disk(bool at_exit, size_t limit) override {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        size_t written = 0;
        if (at_exit)
            while (conversations->size() > 0) {
                granite::core::SavedConversation s = conversations->take(conversations->size() - 1);
                if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.edit_from) && disk.put(std::move(s), kDiskQueueCap)) ++written;
            }
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk_floor);
        const auto spill = [&](const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, int64_t from) {
            if (at_exit) disk.flush();   // one image in RAM at a time
            const int64_t positions = (int64_t) ids.size();
            if (!capture_admit(session().running_bytes() + session().cells_bytes(positions), floor)) {
                granite::log::info("granite serve", "conversation cache: %zu tokens not written to disk (physical RAM admission)", ids.size());
                return;
            }
            granite::core::SavedConversation image;
            std::string se;
            if (!capture(image, ids, imgs, cks, from, se)) {
                granite::log::warn("granite serve", "conversation cache: not written to disk (%s)", se.c_str());
                return;
            }
            if (disk.put(std::move(image), kDiskQueueCap)) ++written;
        };
        const int active = active_;
        const bool slot0_cached = o.batch > 0 && !bs.empty() && bs[0].cached;
        if (live_ok && !live.empty() && !slot0_cached && !disk_has(live, live_imgs, checks, edit_from)) {
            set_active(0);
            spill(live, live_imgs, checks, edit_from);
        }
        for (int b = 0; b < (int) bs.size() && written < limit; ++b) {
            BSlot& sl = bs[(size_t) b];
            if (!sl.cached || sl.active || disk_has(sl.ids, sl.imgs, sl.checks, sl.edit_from)) continue;
            set_active(b);
            spill(sl.ids, sl.imgs, sl.checks, sl.edit_from);
        }
        set_active(active);
        if (at_exit) disk.flush();
        return written;
    }
    LookupCounts lookup_counts() override {
        const granite::model::ModelSession::ExpertCounts c = sessions_[0]->expert_counts();
        return {c.hits, c.lookups, c.offloaded, c.files};
    }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return sessions_[0]->expert_map(total, homes, routed);
    }
    std::vector<CardFacts> card_facts() override {
        std::vector<CardFacts> out;
        const std::vector<granite::model::ModelSession::CardExperts> cards = sessions_[0]->experts_by_card();
        for (const granite::model::ModelSession::CardExperts& c : cards) out.push_back({c.device, c.slots, 0.0, c.bytes, 0});
        // every session's KV is on the main card and on each card that holds a copy of it; another card holds experts only
        int64_t kv = 0;
        for (const auto& s : sessions_) kv = kv < 0 || s->kv_bytes() < 0 ? -1 : kv + s->kv_bytes();
        for (size_t i = 0; i < out.size(); ++i)
            if (i == 0 || cards[i].kv) out[i].kv_bytes = kv;
        return out;
    }
    bool capture_admit(uint64_t need, uint64_t floor) override {
        return granite::platform::ram_guard_level() == granite::platform::RamLevel::Ok &&
               granite::core::conversation_memory_admit(granite::core::conversation_available_memory(), need, floor);
    }
    /// The session's conversation as an image: its running state and its positional state by layer.
    bool capture(granite::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                 const std::vector<ConvCheckpoint>& cks, int64_t from, std::string& e) {
        const int64_t positions = (int64_t) ids.size();
        image.live.ids = ids;
        image.live.imgs = imgs;
        granite::model::Result r = save_running_now(image.live.state_a, positions);
        if (r.ok()) r = session().save_cells(image.kv, positions);
        if (!r.ok()) { e = r.message; return false; }
        image.checkpoints = cks;
        image.edit_from = from;
        return true;
    }
    // The outgoing conversation leaves the session for the RAM tier, or the disk tier when there is no room or the
    // session goes on holding it (`kept`) and only the disk lacks it.
    bool park_current(size_t held, int64_t kept) override {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        if ((!conversations->enabled() && !disk.enabled()) || !live_ok || live.empty()) return true;
        if (o.conversation_cache_min_tokens > 0 && (int64_t) live.size() < o.conversation_cache_min_tokens) return true;
        int64_t deepest = 0;
        for (const ConvCheckpoint& c : checks) deepest = std::max<int64_t>(deepest, (int64_t) c.ids.size());
        const bool disk_wants = disk.enabled() && !(kept > 0 && kept >= deepest) && !disk_has(live, live_imgs, checks, edit_from);
        bool to_disk = !conversations->enabled() || kept > 0;
        if (to_disk && !disk_wants) return true;
        const int64_t positions = (int64_t) live.size();
        const size_t estimate = session().running_bytes() + session().cells_bytes(positions);
        const bool ram_room = !to_disk && conversations->make_room(estimate, held);
        if (!to_disk && !ram_room && disk_wants) to_disk = true;
        if (to_disk ? disk.queued_bytes() + estimate > kDiskQueueCap : !ram_room) return true;
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0);
        if (!capture_admit(estimate, floor)) {
            granite::log::info("granite serve", "conversation cache: %zu tokens not parked (physical RAM admission)", live.size());
            return true;
        }
        granite::core::SavedConversation image;
        if (!capture(image, live, live_imgs, checks, edit_from, err)) return false;
        (void) (to_disk ? disk.put(std::move(image), kDiskQueueCap) : conversations->put(std::move(image), held));
        report_conversations();
        for (auto& s : conversations->take_spilled())
            if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.edit_from)) disk.put(std::move(s), kDiskQueueCap);
        return true;
    }
    bool slot0_solo() const override { return o.batch > 0; }

    /// The running state at `to`, kept in the chain; the oldest goes first past --prompt-cache.
    bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt) {
        if (o.prompt_cache <= 0 || to < 1) return true;
        ckd_finish();   // the save before this one lands first; one that failed has left the chain
        if (touch_check(to, source)) return true;
        ConvCheckpoint c;
        c.source = source;
        c.ids.assign(prompt.begin(), prompt.begin() + to);
        c.imgs = imgs_below(req_imgs, to);
        granite::core::RunningState rs;
        if (const granite::model::Result r = session().running_state(to, true, rs); !r.ok()) {
            err = r.message;
            return false;
        }
        c.state_a.resize(rs.bytes());
        std::memcpy(c.state_a.data(), rs.head.data(), rs.head.size());
        // the state is snapshotted on the device now and moves to the host while the request goes on (each card's part on
        // its own device)
        const std::vector<granite::core::SaveSegment> seg{{c.state_a.data() + rs.head.size(), rs.regions}};
        if (!ckd.save(seg, (cudaStream_t) rs.stream, c.state_a.data(), err)) return false;
        if (!rs.peer_regions.empty()) {
            const granite::core::OnDevice on(rs.peer_device);
            ckd_peer_dev = rs.peer_device;
            const std::vector<granite::core::SaveSegment> ps{{c.state_a.data() + rs.head.size() + rs.regions_bytes(), rs.peer_regions}};
            if (!ckd_peer.save(ps, (cudaStream_t) rs.peer_stream, c.state_a.data(), err)) {
                std::string ignored;   // the first card's part is still on its way into bytes that go with `c`
                (void) ckd.finish(ignored);
                return false;
            }
        }
        keep_check(std::move(c));
        return true;
    }

    /// The running state as it is now, into `to`: when this returns it has landed.
    granite::model::Result save_running_now(granite::core::CheckpointBytes& to, int64_t pos) {
        granite::core::RunningState rs;
        if (const granite::model::Result r = session().running_state(pos, true, rs); !r.ok()) return r;
        to.resize(rs.bytes());
        std::memcpy(to.data(), rs.head.data(), rs.head.size());
        std::string e;
        if (!granite::core::running_copy_out(rs, to.data(), e)) return {granite::model::Status::Error, e};
        return {};
    }
    /// ASK: the model reads `ids` at the position the state stands and names the one of `letters` it scores highest;
    /// the state then goes back to that position, so the reply the question is about goes on as if nothing had been
    /// asked.  The rows leave the drafter's context alone, take no draw of the request's and produce no token of it.
    /// False and `why`: the reply goes on without an answer.
    /// The rows are read in the mode the reply is in: a reply being written with the residual edit is asked of the
    /// edited model.  Their time is the reply's too, counted in the `decode_ms` this request reports when it ends.
    bool ask_letter(const std::vector<int32_t>& ids, const std::vector<int32_t>& letters, int64_t pos, int32_t& letter,
                    double& ms, std::string& why) {
        const Clock::time_point t0 = Clock::now();
        const auto done = [&](bool ok) {
            ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return ok;
        };
        if (!question_fits(pos, (int64_t) ids.size(), o.max_context)) {
            why = "the question does not fit the context";
            return done(false);
        }
        granite::core::CheckpointBytes& hold = ask_hold_;   // one block, reused: a question holds no memory of its own
        if (const granite::model::Result r = save_running_now(hold, pos); !r.ok()) {
            session().clear_launch_error();   // answered here, so the reply that goes on does not read it as its own
            why = r.message;
            return done(false);
        }
        ask_logits_.assign((size_t) n_vocab, 0.0f);   // the head's row, kept between questions
        std::vector<float>& logits = ask_logits_;
        granite::model::Result r;
        session().drafter_quiet(true);
        if (ids.size() > 1) {
            granite::model::PrefillRequest pr;
            pr.tokens = ids.data();
            pr.n_tokens = (int) ids.size() - 1;
            pr.pos = pos;
            pr.rows_after = 1;
            pr.total_tokens = pr.n_tokens;
            r = session().prefill_chunk(pr);
        }
        if (r.ok()) {
            granite::model::DecodeRequest d;
            d.tokens = ids.data() + (ids.size() - 1);
            d.n_tokens = 1;
            d.pos = pos + (int64_t) ids.size() - 1;
            d.logits = logits.data();
            r = session().decode_window(d);
        }
        session().drafter_quiet(false);
        const granite::model::Result back = restore_running_from(hold, pos);
        // the question's own failure is answered here, so the cards do not hand it to the reply that goes on
        if (!r.ok() || !back.ok()) session().clear_launch_error();
        if (!back.ok()) {
            live_ok = false;   // the session may be anywhere in those rows: the next request reads its prompt again
            why = back.message;
            return done(false);
        }
        if (!r.ok()) {
            why = r.message;
            return done(false);
        }
        letter = -1;
        for (const int32_t id : letters)
            if (id >= 0 && id < n_vocab && (letter < 0 || logits[(size_t) id] > logits[(size_t) letter])) letter = id;
        if (letter < 0) {
            why = "no letter of the question is a token of this model";
            return done(false);
        }
        return done(true);
    }

    /// ASK between requests: the question is read where the last reply ended, and the state goes back there. The rows
    /// read ahead of the next prompt (after_reply) are dropped first: the question is about the reply, not about them.
    void ask_after_reply() override {
        Asked q;
        const AskWhen when = take_ask(q, runs);
        const auto fail = [&q](const std::string& why) {
            std::printf("ASK ERR %lld %s\n", (long long) q.tag, why.c_str());
            std::fflush(stdout);
        };
        if (when == AskWhen::none || when == AskWhen::later) return;   // none waiting, or one whose request is to come
        if (when == AskWhen::older) return fail("the reply this question was asked of is no longer the session's");
        if (batch_on()) return fail("a question needs one request at a time");
        if (ask_pos < 0 || ask_pos > (int64_t) live.size()) return fail("no reply of this conversation has just ended");
        if (ahead > 0) {
            live.resize(live.size() - (size_t) ahead);
            ahead = 0;
        }
        std::vector<int32_t> ids;
        ids.reserve(q.ids.size() + 1);
        if (ask_tail >= 0 && ask_tail != q.ids[0]) ids.push_back(ask_tail);
        ids.insert(ids.end(), q.ids.begin(), q.ids.end());
        int32_t letter = -1;
        double ms = 0;
        std::string why;
        if (!ask_letter(ids, q.letters, ask_pos, letter, ms, why)) return fail(why);
        std::printf("LETTER %lld %d %.1f\n", (long long) q.tag, (int) letter, ms);
        std::fflush(stdout);
    }

    /// A checkpoint's or a parked conversation's running state back into the session.
    granite::model::Result restore_running_from(const granite::core::CheckpointBytes& from, int64_t pos) {
        granite::core::RunningState rs;
        if (const granite::model::Result r = session().running_state(pos, false, rs); !r.ok()) return r;
        if (from.size() != rs.bytes()) return {granite::model::Status::Error, "a checkpoint's running state has the wrong size"};
        std::string e;
        if (!granite::core::running_copy_in(rs, from.data(), e)) return {granite::model::Status::Error, e};
        return session().running_restored(pos, from.data());
    }

    /// The host blocks the checkpoints take (page-locked, their pages written) and the device buffer a save is
    /// snapshotted into, held before the models' RAM and VRAM tiers are sized so they plan beside them.
    void reserve_checkpoints() {
        if (o.prompt_cache <= 0) return;
        const size_t bytes = session().running_bytes();
        if (bytes == 0) return;
        // one block more: the question a reply is asked about itself holds the running state while it is read
        const size_t keep = (size_t) (o.prompt_cache + 1) * (size_t) std::max(o.batch, 1) + 1;
        if (!granite::core::CheckpointBytes::allocator_type::reserve(bytes, keep, &granite::core::kCheckpointPin))
            granite::log::warn("granite serve", "checkpoint blocks not reserved: out of host memory");
        if (std::string e; !ckd.reserve(bytes, e)) granite::log::warn("granite serve", "deferred checkpoint copy off: %s", e.c_str());
        granite::core::RunningState rs;   // a split model's second card keeps a spare of its own part
        if (session().running_state(0, false, rs).ok() && !rs.peer_regions.empty()) {
            const granite::core::OnDevice on(rs.peer_device);
            ckd_peer_dev = rs.peer_device;
            if (std::string e; !ckd_peer.reserve(granite::core::RunningState::sum(rs.peer_regions), e))
                granite::log::warn("granite serve", "deferred checkpoint copy off on the second card: %s", e.c_str());
        }
    }

    granite::model::ModelSession& session() { return *sessions_[(size_t) active_]; }
    void set_active(int slot) { active_ = slot; }
    void set_slot_sampling(int slot, const granite::kernels::SamplerParams& sp) { slot_sampling_[(size_t) slot] = sp; }
    const granite::model::ModelDesc& desc() const { return model_.desc(); }
    /// The draft windows' policy (granite/spec/draft_policy.hpp): learns this machine's round times and the drafter's
    /// acceptance across requests.
    std::optional<granite::spec::DraftPolicy> policy, bpolicy;
    /// Prompt lookup (--suffix-draft) for a model whose sessions take copied drafts: the solo request's history.
    bool lookup_on() const { return o.suffix_draft > 0 && sessions_[0]->copy_drafts(); }
    std::optional<granite::spec::SuffixDrafter> sfx;
    /// --draft-log FILE, opened once.
    FILE* draft_log() {
        static FILE* const f = std::fopen(granite::core::diagnostics().draft_log.c_str(), "a");
        return f;
    }

private:
    bool memory_reply(long long reserve, int64_t slots, std::string* reply) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        char line[160];
        char held[48] = "";   // a session with no cache names no slots
        if (slots >= 0) std::snprintf(held, sizeof held, " expert_slots=%lld", (long long) slots);
        std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld%s vram_free_mib=%lld\n", reserve, held,
                      (long long) (free_b >> 20));
        if (reply != nullptr) *reply = line;
        else std::fputs(line, stdout);
        return true;
    }

    granite::core::CheckpointBytes ask_hold_;   // ASK: the running state of the reply a question is asked about
    std::vector<float> ask_logits_;             // ... and the row the letter is read from
    std::optional<granite::program::grammar::PackVocab> vocab_;
    granite::model::LoadedModel& model_;
    std::vector<std::unique_ptr<granite::model::ModelSession>> sessions_;
    std::vector<granite::kernels::SamplerParams> slot_sampling_;
    int active_ = 0;
};

class SessionRequest final : public Request {
public:
    explicit SessionRequest(SessionRuntime& runtime) : Request(runtime), rt_(runtime) {}

    void decode_state_begin() {
        draws_ = 0;
        n_draft_ = 0;
        drafts_.assign((size_t) max_window(), 0);
        conf_.assign((size_t) max_window(), 0.0f);
        sbuf_.assign((size_t) max_window(), 0);
        n_tree_ = 0;
        tree_ = false;
        tree_ids_.assign((size_t) max_window(), 0);
        tree_up_.assign((size_t) max_window(), -1);
        tree_conf_.assign((size_t) max_window(), 0.0f);
        if (rt_.sfx) {
            rt_.sfx->reset();
            for (int64_t t : ids) rt_.sfx->append((int32_t) t);
        }
    }
    void decode_stats_begin() {
        counts0_ = rt_.session().expert_counts();
        draft_log_ = granite::core::diagnostics().draft_log.empty() ? nullptr : rt_.draft_log();
        if (draft_log_ != nullptr) {
            std::fprintf(draft_log_, "R temp=%g S=%d\n", (double) req_temperature, max_window());
            std::fflush(draft_log_);
        }
    }
    int max_window() const { return rt_.session().max_window(); }
    // The drafter's path or, where it left one that promises more tokens per ms, its tree. A path of drawn drafts is
    // kept by speculative sampling, which gives the model's distribution only where no draw goes untested because of
    // its own value or of what was drawn after it: such a window grows a draft at a time, and nothing else about the
    // round is chosen by the draws. The tree of best guesses is weighed against such a path by what the draws do not
    // move: the rate drawn drafts would have along the tree's own first guesses. A tree's rows draw as the model does.
    int draft_window() {
        drawn_ = n_draft_ > 0 && rt_.session().drafts_drawn();
        int T = rt_.policy->window(conf_.data(), n_draft_, drawn_);
        tree_ = false;
        fixed_t_ = 1;
        fixed_rate_ = 0.0;
        if (n_tree_ > 0 || drawn_) {
            double rate = 0.0, path = 0.0;
            const int Tt = rt_.policy->tree_window(tree_conf_.data(), tree_up_.data(), n_tree_, &rate);
            if (drawn_) {
                std::array<float, granite::spec::DraftPolicy::kMaxT> guess{};
                int n = 0;   // each draft the first after the one before
                for (int i = 0, up = -1; i < n_tree_ && n < (int) guess.size(); ++i)
                    if (tree_up_[(size_t) i] == up) {
                        guess[(size_t) n++] = tree_conf_[(size_t) i];
                        up = i;
                    }
                path = rt_.policy->window_rate(guess.data(), n, true);
            } else path = rt_.policy->window_rate(conf_.data(), n_draft_);
            const bool rows = hist_n == 0;   // the penalties count over a path's rows
            if (rows && n_tree_ > 0 && rate > path) {
                T = Tt;
                tree_ = true;
            }
            fixed_t_ = Tt;
            fixed_rate_ = rows ? std::max(rate, path) : path;
        }
        return (int) std::max<int64_t>(1, std::min<int64_t>(T, runtime_.o.max_context - p));
    }
    // a lookup proposal takes the window when its first token is the drafter's (or the drafter has none) and the policy
    // expects more tokens per ms from it. Against drawn drafts the drafter's side is its tree of best guesses, its
    // first draft and its rate, which no draw moves
    void lookup_window(int& T, bool& from_sfx, int& sfx_match) {
        if (!rt_.sfx || first_window || ppl != nullptr) return;
        const int most = (int) std::min<int64_t>(max_window(), runtime_.o.max_context - p);
        if (most < 2) return;
        const int k = rt_.sfx->propose(most - 1, sbuf_.data());
        sfx_match = rt_.sfx->last_match();
        if (k <= 0) return;
        granite::spec::DraftPolicy::Pick pk;
        if (drawn_) {
            if (n_tree_ > 0 && sbuf_[0] != tree_ids_[0]) return;
            pk = rt_.policy->choose_over(fixed_t_, fixed_rate_, k, sfx_match);
        } else {
            if (n_draft_ > 0 && sbuf_[0] != drafts_[0]) return;
            pk = rt_.policy->choose_window(conf_.data(), n_draft_, k, sfx_match);
        }
        if (pk.lookup) {
            T = std::min(pk.t, most);
            from_sfx = true;
        }
    }
    void fill_drafts(int T, bool from_sfx) {
        tree_ = tree_ && !from_sfx;
        const std::vector<int32_t>& src = from_sfx ? sbuf_ : tree_ ? tree_ids_ : drafts_;
        for (int i = 1; i < T; ++i) window[(size_t) i] = src[(size_t) i - 1];
        own_drafts_ = !from_sfx;
    }
    int32_t* history_stage() {
        history_.resize(window.size() * hist_n);
        return history_.data();
    }
    bool run_window(int T, int e0) {
        granite::model::DecodeRequest d;
        d.tokens = window.data();
        d.n_tokens = T;
        d.pos = p;
        const bool own = own_drafts_ && e0 == 0 && ppl == nullptr && T > 1 && !guessed;
        d.drawn_drafts = own && !tree_;
        tree_kept_ = -1;
        if (own && tree_) d.tree_accepted = &tree_kept_;
        d.guess = guessed;
        d.forced = ppl == nullptr ? e0 : 0;
        (T > 1 ? d.row_tokens : d.next_token) = outv.data();
        d.sampling = &req_sp;
        d.history = hist_n > 0 ? history_.data() : nullptr;
        d.history_len = hist_n;
        req_sp.counter = draws_ - (uint64_t) e0;   // prompt rows draw nothing: row e0 is the reply's next draw
        forced_ = e0;
        const granite::model::Result r = rt_.session().decode_window(d);
        if (!r.ok()) error_ = r.message;
        if (r.ok() && tree_kept_ >= 0) {
            // the kept drafts: each the draft after the one before whose token is the pick there; the window's rows
            // become that path, as the session holds it
            kept_.fill(false);
            for (int k = 0, up = -1; k < tree_kept_; ++k)
                for (int i = up + 1; i < T - 1 && i < (int) kept_.size(); ++i)
                    if (tree_up_[(size_t) i] == up && tree_ids_[(size_t) i] == outv[(size_t) k]) {
                        kept_[(size_t) i] = true;
                        up = i;
                        break;
                    }
            for (int i = 1; i <= tree_kept_; ++i) window[(size_t) i] = outv[(size_t) i - 1];
        }
        return r.ok();
    }
    bool takes_guess() const { return rt_.session().takes_guess(); }
    const char* window_error() const { return error_.c_str(); }
    int accept_drafts(int T) {
        if (tree_kept_ >= 0) return tree_kept_;
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
        return a;
    }
    bool resample_row(int row, int64_t, const std::vector<float>& bias, int32_t& tok, std::string& e) {
        const granite::model::Result r = rt_.session().resample_row(row, bias.data(), tok);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    bool copy_logits(int row, float* out) { return rt_.session().copy_logits(row, out).ok(); }
    bool row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
        return rt_.session().row_logprobs(row0, n, picks, top, out).ok();
    }
    void note_draft_probs(bool from_sfx) {
        window_tree_ = tree_ && !from_sfx;
        window_drawn_ = drawn_ && !tree_ && !from_sfx;
        if (from_sfx) window_conf_.clear();
        else if (window_tree_) {
            window_conf_.assign(tree_conf_.begin(), tree_conf_.begin() + n_tree_);
            window_up_.assign(tree_up_.begin(), tree_up_.begin() + n_tree_);
        } else window_conf_.assign(conf_.begin(), conf_.begin() + n_draft_);
    }
    // each row's pick is the draw of its own index, whatever the width of the window
    void commit(int keep) { draws_ += (uint64_t) (keep - forced_); }
    void on_token(int32_t tok) {
        if (rt_.sfx) rt_.sfx->append(tok);
    }
    // The next window's drafts start before this window's tokens go out, which run in their shadow.
    template <class After>
    bool draft_next(int T, int a, bool will_draft, After& after_launch) {
        n_draft_ = 0;
        n_tree_ = 0;
        if (!will_draft || max_window() < 2) return true;
        const int n = drafts_ahead(T, max_window());
        if (granite::model::Result r = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n); !r.ok()) {
            if (r.status == granite::model::Status::NotImplemented) return true;
            runtime_.err = r.message;
            return false;
        }
        after_launch();
        // room for every draft the session makes (a block drafter may make more than asked, the policy picks); a draft
        // no window can hold need not be made, but a lookup proposal is matched against the first
        const auto need = [this](const float* c, int j, int m) { return (j == 0 && rt_.sfx) || rt_.policy->may_verify(c, j, m); };
        if (granite::model::Result r = rt_.session().draft_end(drafts_.data(), conf_.data(), max_window() - 1, n_draft_, need); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        // the same block as a tree, where the session leaves one
        if (n_draft_ > 0 && ppl == nullptr)
            n_tree_ = rt_.session().draft_tree(tree_ids_.data(), tree_up_.data(), tree_conf_.data(), max_window() - 1);
        return true;
    }
    void window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1) {
        if (draft_log_ == nullptr) return;
        const auto msd = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        std::fprintf(draft_log_, "W %d %d %d %.3f %.3f %.3f", T, a, from_sfx ? 1 : window_tree_ ? 2 : 0, msd(round0, tw0), msd(tw0, tw1),
                     msd(tw1, Clock::now()));
        for (float c : window_conf_) std::fprintf(draft_log_, " %.4f", (double) c);
        std::fputc('\n', draft_log_);
    }
    void observe_policy(bool from_sfx, int T, int a, int sfx_match, Clock::time_point round0) {
        if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - round0).count() - rt_.session().once_ms();
        if (from_sfx) rt_.policy->observe(true, T, a, sfx_match, ms);
        else if (!window_tree_) rt_.policy->observe_window(window_conf_.data(), T, a, ms, window_drawn_);
        else if (tree_kept_ >= 0) rt_.policy->observe_tree(window_conf_.data(), window_up_.data(), kept_.data(), T, a, ms);
        else rt_.policy->observe(false, T, a, 0, ms);   // the session read the tree's rows as a path
    }
    void shed_low() { rt_.shed_if_low(); }
    /// ASK, between two windows: `x` is the pick no window has read, `pos` where the state stands.  The reply goes on
    /// either way; a question that could not be answered says so and nothing else changes.
    void ask(int32_t x, int64_t pos) {
        Runtime::Asked q;
        const Runtime::AskWhen when = rt_.take_ask(q, rt_.runs);
        if (when == Runtime::AskWhen::none || when == Runtime::AskWhen::later) return;
        if (when == Runtime::AskWhen::older) {   // it was asked of a reply this request has already replaced
            std::printf("ASK ERR %lld the reply this question was asked of is no longer the session's\n", (long long) q.tag);
            std::fflush(stdout);
            return;
        }
        std::vector<int32_t> ids;
        ids.reserve(q.ids.size() + 1);
        // the state does not hold this pick yet: without it the model reads its answer one token short. A reply that
        // ended wrote the mark the question's own rows open with, so that mark is not read twice.
        if (x != q.ids[0]) ids.push_back(x);
        ids.insert(ids.end(), q.ids.begin(), q.ids.end());
        int32_t letter = -1;
        double ms = 0;
        std::string why;
        if (rt_.ask_letter(ids, q.letters, pos, letter, ms, why))
            std::printf("LETTER %lld %d %.1f\n", (long long) q.tag, (int) letter, ms);
        else
            std::printf("ASK ERR %lld %s\n", (long long) q.tag, why.c_str());
        std::fflush(stdout);
    }

private:
    Flow prepare_image() override;
    Flow decode() override { return decode_loop(*this); }
    bool checkpoint_mount(const ConvCheckpoint& c) override {
        const granite::model::Result r = rt_.restore_running_from(c.state_a, (int64_t) c.ids.size());
        if (!r.ok()) runtime_.err = r.message;
        return r.ok();
    }
    Flow set_sampling() override {
        hist_n = req_sp.penalty_last_n;
        const granite::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
        if (!r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        return Flow::proceed;
    }
    Flow set_edit(bool on) override {
        if (!runtime_.switches_edit) return Flow::proceed;   // no edit, or one every row takes
        const granite::model::Result r = rt_.session().set_edit(on);
        if (!r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        return Flow::proceed;
    }
    Flow read_to(int64_t to) override;
    int tail_rows() const override {
        if (in_slot || ppl != nullptr) return 1;
        return rt_.session().prompt_tail_rows() - (req_opening >= 0 && rt_.session().takes_guess() ? 1 : 0);
    }
    void slot_bind() override { rt_.set_active(slot_b); }
    // a slot's prompt lookup history: the conversation, then the token its first window feeds
    void slot_init(BSlot& sl) override {
        if (!rt_.lookup_on()) return;
        sl.sfx = std::make_unique<granite::spec::SuffixDrafter>(std::max(1, runtime_.o.suffix_draft), 64,
                                                               (size_t) runtime_.o.max_context + 4096);
        for (int32_t t : runtime_.live) sl.sfx->append(t);
        sl.sfx->append(x);
    }
    Flow restore_image() override {
        const int64_t positions = (int64_t) incoming->live.ids.size();
        // a conversation stored by a build whose running state had another layout is read again, not mounted
        bool sized = incoming->live.state_a.size() == rt_.session().running_bytes();
        for (const ConvCheckpoint& c : incoming->checkpoints) sized = sized && c.state_a.size() == rt_.session().running_bytes();
        granite::model::Result r = sized ? rt_.session().restore_cells(incoming->kv, positions)
                                        : granite::model::Result{granite::model::Status::Error, "its running state has another size"};
        if (r.ok()) r = rt_.restore_running_from(incoming->live.state_a, positions);
        if (r.ok()) r = rt_.session().set_history(incoming->live.ids.data(), positions);
        if (!r.ok()) {
            granite::log::warn("granite serve", "conversation cache: restoring a parked conversation failed (%s); reading the prompt from the start", r.message.c_str());
            incoming.reset();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        }
        return Flow::proceed;
    }
    void adopt_checkpoints() override { runtime_.checks = std::move(incoming->checkpoints); }
    void slot_unbind() override { rt_.set_active(0); }
    void slot_set_sampling(int slot) override { rt_.set_slot_sampling(slot, req_sp); }
    bool turn_checkpoint_at_last_token() const override { return true; }
    int ahead_rows() const override { return rt_.session().reads_ahead() ? rt_.session().prompt_tail_rows() : 0; }
    bool read_ahead(const std::vector<int32_t>& rows, int64_t at) override {
        granite::model::DecodeRequest d;
        d.tokens = rows.data();
        d.n_tokens = (int) rows.size();
        d.pos = at;
        d.ahead = true;
        const granite::model::Result r = rt_.session().decode_window(d);
        if (!r.ok()) granite::log::warn("granite serve", "reading ahead of the next prompt failed: %s", r.message.c_str());
        return r.ok();
    }
    bool goes_back_to(int64_t p) const override { return rt_.session().goes_back_to(p); }
    DoneCounts done_counts() override {
        const granite::model::ModelSession::ExpertCounts c = rt_.session().expert_counts();
        DoneCounts dc;
        dc.hits = c.hits - counts0_.hits;
        dc.lookups = c.lookups - counts0_.lookups;
        dc.offloaded = c.offloaded - counts0_.offloaded;
        dc.file_blobs = c.files - counts0_.files;
        return dc;
    }
    void report_request(const DoneCounts& dc) override { report_expert_counts(dc); }

    void progress_line(const char* tag, int64_t at_pos) {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
        granite::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                               ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
    }

    SessionRuntime& rt_;
    std::vector<Block> blocks_;
    std::vector<int32_t> history_;
    uint64_t draws_ = 0;
    int forced_ = 0;   // the last window's prompt rows
    bool own_drafts_ = false;   // the window's drafts are the drafter's (fill_drafts), not a lookup proposal
    std::vector<int32_t> drafts_, sbuf_;
    std::vector<float> conf_, window_conf_;
    int n_draft_ = 0;
    // the same block as a tree (ModelSession::draft_tree): its drafts, the draft each follows, their chances
    std::vector<int32_t> tree_ids_, tree_up_, window_up_;
    std::vector<float> tree_conf_;
    int n_tree_ = 0;
    bool tree_ = false;          // the window's drafts are the tree's first
    bool drawn_ = false;         // the block's path is of drawn drafts (ModelSession::drafts_drawn)
    int fixed_t_ = 1;            // then the round's window and rate by what no draw moves, which a lookup is weighed
    double fixed_rate_ = 0.0;    // against
    bool window_drawn_ = false;  // and the last window's drafts were that path
    bool window_tree_ = false;   // and so were the last window's
    int tree_kept_ = -1;         // the drafts the session kept of them; -1: it read the rows as a path
    std::array<bool, granite::spec::DraftPolicy::kMaxT> kept_{};   // which
    FILE* draft_log_ = nullptr;
    granite::model::ModelSession::ExpertCounts counts0_;
    std::string error_;
    size_t next_block_ = 0;
    double live_ms_ = -1e9;
};

// A slot's window of one round: what it feeds, what it drew, and the penalty history rows of its draws.
struct SlotWin {
    int T = 1;
    bool from_sfx = false;   // the drafts are a lookup proposal behind a match of `match` tokens
    bool drawn = false;      // the drafter's drafts are draws from its distribution (ModelSession::drafts_drawn)
    int match = 0;
    std::vector<int32_t> win, out, history;
    float chance[granite::spec::DraftPolicy::kMaxT] = {};
    Clock::time_point round0;
    granite::model::DecodeRequest d;
    // set by slot_window_accept: the accepted drafts, the tokens' line, the finish reason, the drafts to start next
    int a = 0;
    std::string line;
    const char* fin = nullptr;
    int want = 0;
    bool drafting = false;
};

// The slot's next window: its anchor and the drafts its drafter left (as many as the draft policy takes).
void SessionRuntime::slot_window_begin(int b, SlotWin& w, int limit) {
    BSlot& sl = bs[(size_t) b];
    const int most = (int) std::min<int64_t>({(int64_t) sessions_[(size_t) b]->max_window(), o.max_context - sl.p, (int64_t) std::size(sl.dr) + 1, (int64_t) limit});
    // drawn drafts, as in the solo loop: the window grows a draft at a time and no lookup is weighed against the draws
    w.drawn = sl.n_dr > 0 && sessions_[(size_t) b]->drafts_drawn();
    w.T = std::max(1, std::min(bpolicy->window(sl.dprob, sl.n_dr, w.drawn), most));
    w.from_sfx = false;
    w.match = 0;
    if (sl.sfx && most >= 2) {   // a lookup proposal, as in the solo loop
        const int k = sl.sfx->propose(most - 1, sl.sbuf);
        w.match = sl.sfx->last_match();
        if (k > 0 && !w.drawn && (sl.n_dr == 0 || sl.sbuf[0] == sl.dr[0])) {
            const granite::spec::DraftPolicy::Pick pk = bpolicy->choose_window(sl.dprob, std::min(sl.n_dr, most - 1), k, w.match);
            if (pk.lookup) {
                w.T = std::min(pk.t, most);
                w.from_sfx = true;
            }
        }
    }
    const int T = w.T;
    std::copy(sl.dprob, sl.dprob + (T - 1), w.chance);
    w.win.assign((size_t) T, 0);
    w.out.assign((size_t) T, -1);
    w.win[0] = sl.x;
    std::copy(w.from_sfx ? sl.sbuf : sl.dr, (w.from_sfx ? sl.sbuf : sl.dr) + (T - 1), w.win.begin() + 1);
    granite::kernels::SamplerParams& sp = slot_sampling_[(size_t) b];
    w.d = {};
    w.d.tokens = w.win.data();
    w.d.n_tokens = T;
    w.d.pos = sl.p;
    (T > 1 ? w.d.row_tokens : w.d.next_token) = w.out.data();
    w.d.sampling = &sp;
    w.d.drawn_drafts = !w.from_sfx && T > 1;
    if (sl.pen_n > 0) {
        w.history.resize((size_t) T * sl.pen_n);
        granite::kernels::penalty_rows(sl.ids.data(), (int64_t) sl.ids.size(), w.win.data(), T, sl.pen_n, w.history.data());
        w.d.history = w.history.data();
        w.d.history_len = sl.pen_n;
    }
    sp.counter = (uint64_t) sl.produced;
}

// The slot's window is drawn: the accepted drafts, the grammar's mask, the logprobs, the tokens out, the slot's next drafts
// (made while the tokens go out), and its end.
bool SessionRuntime::slot_window_finish(int b, SlotWin& w) {
    if (!slot_window_accept(b, w)) return false;
    if (w.want > 0) {
        const granite::model::Result r = session().draft_begin(bs[(size_t) b].x, bs[(size_t) b].p, w.want);
        if (!r.ok() && r.status != granite::model::Status::NotImplemented) {
            std::printf("ERR %s\n", r.message.c_str());
            set_active(0);
            return false;
        }
        w.drafting = r.ok();
    }
    return slot_window_end(b, w);
}

// The window's accepted drafts, grammar, logprobs and tokens; whether drafts follow (w.want).
bool SessionRuntime::slot_window_accept(int b, SlotWin& w) {
    std::vector<float> lp_rows;   // a logprobs slot's kept rows (row_logprobs)
    bool grammar_dead = false;    // the grammar allowed no token: the slot ends as an error after this window
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        set_active(0);
        return false;
    };
    BSlot& sl = bs[(size_t) b];
    set_active(b);
    const int T = w.T;
    std::vector<int32_t>& win_ = w.win;
    std::vector<int32_t>& out_ = w.out;
    int a = 0;
    while (a < T - 1 && win_[(size_t) a + 1] == out_[(size_t) a]) ++a;
    if (sl.guard != nullptr && sl.guard->on()) {
        // the first pick the grammar refuses is drawn again under its mask, and the window ends there; with no token
        // allowed at all the slot ends after it, as an error
        const int miss = sl.guard->scan(out_.data(), a + 1, 0);
        if (miss >= 0) {
            int32_t y = -1;
            std::string why;
            const granite::program::grammar::Redraw verdict = sl.guard->redraw(
                {},
                [&](const std::vector<float>& bias, int32_t& t) {
                    const granite::model::Result r = session().resample_row(miss, bias.data(), t);
                    if (!r.ok()) why = r.message;
                    return r.ok();
                },
                [&](std::vector<float>& lg) {
                    lg.resize((size_t) n_vocab);
                    const granite::model::Result r = session().copy_logits(miss, lg.data());
                    if (!r.ok()) why = r.message;
                    return r.ok();
                },
                y);
            if (verdict == granite::program::grammar::Redraw::failed) return failed(why.empty() ? "the masked draw failed" : why);
            if (verdict == granite::program::grammar::Redraw::dead) grammar_dead = true;
            else out_[(size_t) miss] = y;
            a = miss;
        }
    }
    sl.drafts_offered += T - 1;
    sl.drafts_accepted += a;
    ++sl.windows;
    std::string line = "BT " + std::to_string(b);
    const char* fin = nullptr;
    const int64_t sent0 = sl.produced;
    if (sl.lp_top >= 0) {   // the kept rows' logprobs, read before the drafts touch the head
        lp_rows.resize((size_t) (a + 1) * granite::kernels::kLogprobStride);
        if (const granite::model::Result r = session().row_logprobs(0, a + 1, out_.data(), sl.lp_top, lp_rows.data()); !r.ok())
            return failed(r.message);
    }
    for (int i = 0; i <= a && fin == nullptr; ++i) {
        const int32_t y = out_[(size_t) i];
        if (sl.lp_top >= 0)   // ahead of the BT line
            granite::protocol::emit_text("BP " + std::to_string(b) +
                                        logprob_fields(lp_rows.data() + (size_t) i * granite::kernels::kLogprobStride, y, sl.lp_top) + "\n");
        sl.ids.push_back(win_[(size_t) i]);
        ++sl.produced;
        ++sl.p;
        sl.x = y;
        if (sl.sfx) sl.sfx->append(y);
        line += " " + std::to_string(y);
        const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
        const bool refused = grammar_dead && i == a;   // the token the grammar refused ends no reply, not even as an end token
        fin = refused ? "error" : eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new || sl.p + 2 > o.max_context ? "length" : nullptr;
    }
    stats_window(b, T - 1, a, (int) (sl.produced - sent0));
    sl.n_dr = 0;
    w.a = a;
    w.line = line;
    w.fin = fin;
    w.want = fin == nullptr && session().max_window() > 1 ? drafts_ahead(T, session().max_window()) : 0;
    w.drafting = false;
    return true;
}

// The tokens go out while the drafts run; then the drafts are read, and the slot ends or goes on.
bool SessionRuntime::slot_window_end(int b, SlotWin& w) {
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        set_active(0);
        return false;
    };
    BSlot& sl = bs[(size_t) b];
    set_active(b);
    const int T = w.T, a = w.a;
    const char* fin = w.fin;
    granite::protocol::emit_text(w.line + "\n");
    granite::core::progress_beat();
    if (w.drafting) {
        const int max_n = std::min(session().max_window() - 1, (int) std::size(sl.dr));
        const auto need = [&](const float* c, int j, int m) { return (j == 0 && sl.sfx) || bpolicy->may_verify(c, j, m); };
        if (const granite::model::Result r = session().draft_end(sl.dr, sl.dprob, max_n, sl.n_dr, need); !r.ok()) return failed(r.message);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - w.round0).count();
        if (w.from_sfx) bpolicy->observe(true, T, a, w.match, ms);
        else bpolicy->observe_window(w.chance, T, a, ms, w.drawn);
    }
    if (fin != nullptr) {
        std::printf("BDONE %d %lld %s %.1f %lld %lld %lld\n", b, (long long) sl.produced, fin,
                    std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count(),
                    (long long) sl.drafts_accepted, (long long) sl.drafts_offered, (long long) sl.windows);
        sl.active = false;
        sl.cached = o.prompt_cache > 0;
        sl.guard.reset();
    }
    std::fflush(stdout);
    return true;
}

// One window of every active slot.  A model that does not batch decodes them one session at a time: the slot's drafts as a
// solo window takes them, then the drafts of its next window, which run while its tokens go out.  A model that does packs the
// windows into groups of at most batch_rows() rows (first fit); a group of several runs as one batch through the weights,
// a lone window as a solo one, and every slot then finishes as above.
bool SessionRuntime::next_batch_window() {
    std::vector<int> act;
    for (int b = 0; b < (int) bs.size(); ++b)
        if (bs[(size_t) b].active) act.push_back(b);
    if (act.empty()) return true;
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        set_active(0);
        return false;
    };
    const int cap = sessions_[(size_t) act[0]]->batch_rows();
    if (cap <= 0) {
        SlotWin w;
        for (const int b : act) {
            set_active(b);
            w.round0 = Clock::now();
            slot_window_begin(b, w, 1 << 20);
            stats_lookups_begin();
            if (const granite::model::Result r = session().decode_window(w.d); !r.ok()) return failed(r.message);
            if (!slot_window_finish(b, w)) return false;
            stats_lookups_end();
        }
        set_active(0);
        return true;
    }
    // the windows of a round share the batch's rows: with no more slots than rows one pass serves all, the rows going to
    // the drafts likeliest kept
    const int n_act = (int) act.size();
    std::vector<SlotWin> wins(act.size());
    std::vector<int> rows(act.size());
    std::vector<std::vector<double>> joint(act.size());
    for (int i = 0; i < n_act; ++i) {
        const BSlot& sl = bs[(size_t) act[(size_t) i]];
        double all = 1.0;
        for (int k = 0; k < sl.n_dr; ++k) joint[(size_t) i].push_back(all *= bpolicy->chance_rate(sl.dprob[k]));
    }
    const std::vector<int> share = batch_shares(joint, cap);
    for (int i = 0; i < n_act; ++i) {
        slot_window_begin(act[(size_t) i], wins[(size_t) i], share[(size_t) i]);
        rows[(size_t) i] = wins[(size_t) i].T;
    }
    for (const std::vector<size_t>& group : batch_groups(rows, cap)) {
        const Clock::time_point t0 = Clock::now();
        stats_lookups_begin();
        if (group.size() == 1) {
            if (const granite::model::Result r = sessions_[(size_t) act[group[0]]]->decode_window(wins[group[0]].d); !r.ok()) return failed(r.message);
        } else {
            std::vector<granite::model::ModelSession*> ss;
            std::vector<granite::model::DecodeRequest> rq;
            for (const size_t i : group) {
                ss.push_back(sessions_[(size_t) act[i]].get());
                rq.push_back(wins[i].d);
            }
            if (const granite::model::Result r = ss[0]->decode_batch(ss.data(), rq.data(), (int) group.size()); !r.ok()) return failed(r.message);
        }
        // every slot's tokens, then the group's drafts, then each slot's tokens out and drafts read
        std::vector<granite::model::ModelSession*> ds;
        std::vector<int32_t> anchors;
        std::vector<int64_t> dpos;
        std::vector<int> dn;
        for (const size_t i : group) {
            wins[i].round0 = t0;
            if (!slot_window_accept(act[i], wins[i])) return false;
            if (wins[i].want > 0) {
                const BSlot& sl = bs[(size_t) act[i]];
                ds.push_back(sessions_[(size_t) act[i]].get());
                anchors.push_back(sl.x);
                dpos.push_back(sl.p);
                dn.push_back(wins[i].want);
            }
        }
        if (!ds.empty()) {
            granite::model::Result r;
            for (size_t i = 0; i < ds.size() && r.ok(); ++i) r = ds[i]->draft_begin(anchors[i], dpos[i], dn[i]);
            if (!r.ok() && r.status != granite::model::Status::NotImplemented) return failed(r.message);
            for (const size_t i : group) wins[i].drafting = r.ok() && wins[i].want > 0;
        }
        stats_lookups_end();
        for (const size_t i : group)
            if (!slot_window_end(act[i], wins[i])) return false;
    }
    set_active(0);
    return true;
}

Flow SessionRuntime::run_request() {
    SessionRequest request(*this);
    return request.execute();
}

// Each run of pad tokens takes the next picture's rows from the request's embeddings file.
Flow SessionRequest::prepare_image() {
    // a session keeps one row of logits, so the gate scores one row per window
    if (const Flow flow = begin_quality_gate(runtime_.o.ppl_base, runtime_.o.ppl_out, 1); flow != Flow::proceed) return flow;
    if (!geni) return Flow::proceed;
    std::string bad;
    std::ifstream ef(emb_path, std::ios::binary);
    if (!ef) bad = "cannot open " + emb_path;
    const int64_t vpad = runtime_.o.video_pad_id;
    const auto is_pad = [&](int64_t id) { return id == runtime_.o.image_pad_id || (vpad >= 0 && id == vpad); };
    for (int64_t i = 0; bad.empty() && i < n;) {
        if (!is_pad(ids[(size_t) i])) { ++i; continue; }
        int32_t hdr[5];
        if (!ef.read((char*) hdr, sizeof hdr) || hdr[0] != kEmbeddingsMagic) { bad = "bad embeddings file"; break; }
        if (hdr[1] <= 0 || hdr[4] != rt_.desc().n_embd) { bad = "invalid image embedding shape"; break; }
        // a run is one record's rows: a picture, or one two-frame group of a video (groups sit between their times)
        int64_t run = 0;
        while (i + run < n && run < hdr[1] && ids[(size_t) (i + run)] == ids[(size_t) i]) ++run;
        if (hdr[1] != run || (i + run < n && ids[(size_t) (i + run)] == ids[(size_t) i])) { bad = "the prompt and its images do not match"; break; }
        Block b;
        b.at = i;
        b.n_rows = hdr[1];
        if (hdr[2] > 0 && hdr[3] > 0 && (int64_t) hdr[2] * hdr[3] == hdr[1]) b.grid = {hdr[2], hdr[3]};
        b.rows.resize((size_t) hdr[1] * (size_t) hdr[4]);
        if (!ef.read((char*) b.rows.data(), (std::streamsize) (b.rows.size() * sizeof(float)))) { bad = "short embeddings file"; break; }
        const int64_t grid[3] = {hdr[1], hdr[2], hdr[3]};
        uint64_t h = fnv1a(grid, sizeof grid);
        h = fnv1a(b.rows.data(), b.rows.size() * sizeof(float), h);
        runtime_.req_imgs.push_back({i, h});
        blocks_.push_back(std::move(b));
        i += run;
    }
    if (bad.empty() && is_pad(ids[(size_t) (n - 1)])) bad = "the prompt must end with text";
    if (!bad.empty()) {
        std::printf("ERR %s\n", bad.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

// Positions at..to: text through the model's prompt path, pictures as rows, then the checkpoint of a turn or root part.
Flow SessionRequest::read_to(int64_t to) {
    if (at == read_from)
        for (next_block_ = 0; next_block_ < blocks_.size() && blocks_[next_block_].at < at;) ++next_block_;
    while (at < to) {
        const bool image = next_block_ < blocks_.size() && blocks_[next_block_].at == at;
        granite::model::Result r;
        if (image) {
            const Block& b = blocks_[next_block_++];
            r = rt_.session().prefill_embeddings(b.rows.data(), b.n_rows, at, b.grid);
            at += b.n_rows;
            if (r.ok()) runtime_.pp_reached = at;
        } else {
            const int64_t end = next_block_ < blocks_.size() ? std::min(to, blocks_[next_block_].at) : to;
            granite::model::PrefillRequest pr;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            const int64_t base = at;
            pr.progress = [this, base](int k) {
                runtime_.pp_reached = base + k;
                progress_line("PP", base + k);
                granite::core::progress_beat();
            };
            pr.live = [this, base](int k) {
                granite::core::progress_beat();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
                if (ms - live_ms_ < 500.0 && ms >= live_ms_) return;
                live_ms_ = ms;
                progress_line("PL", base + k);
            };
            pr.stop = [this] { return runtime_.halted(); };
            r = rt_.session().prefill_chunk(pr);
            at = end;
        }
        if (r.status == granite::model::Status::Refused) {   // no room for this prompt: the engine serves on
            granite::log::warn("granite serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        if (!r.ok()) {
            granite::log::error("granite serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
        progress_line("PP", at);
    }
    if (part_checkpoint(to) &&
        !rt_.checkpoint_at(to, to == root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd, ids)) {
        std::printf("ERR saving a conversation checkpoint failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    return Flow::proceed;
}

// ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms>` per image, or one `ENC ERR <message>`.
// ENCV <video> <out> [k=v ...] (a model that reads the shared preprocessor's patches): one `ENC OK <groups> <nx> <ny>
// <ms> <time,time,...>`, the file holding one record per two-frame group.
void SessionRuntime::enc_command(const std::string& cmd) {
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    std::vector<std::string> replies;
    bool failed = false;
    std::string why;
    const auto fail = [&](const std::string& reason) { failed = true; why = reason; };
    const auto ms_since = [](Clock::time_point t) { return (int) std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto write_record = [&](std::FILE* fo, const std::vector<float>& rows, int n, granite::model::ImageGrid grid) {
        const int32_t width = n > 0 ? (int32_t) (rows.size() / (size_t) n) : 0;
        const int32_t hdr[5] = {kEmbeddingsMagic, n, grid.nx, grid.ny, width};
        return std::fwrite(hdr, sizeof hdr, 1, fo) == 1 && std::fwrite(rows.data(), sizeof(float), rows.size(), fo) == rows.size();
    };
    const auto close_file = [](std::FILE* fo) { return fo == nullptr || std::fclose(fo) == 0; };   // what the buffer held may fail here
    if (video) {
        std::string vpath, opath;
        granite::vision::VideoOptions vo;
        const granite::vision::Geometry geo;
        vo.group_tokens = geo.max_tokens;
        granite::vision::Video v;
        const auto te = Clock::now();
        if (!session().reads_patches()) fail("this model reads no video");
        else if (!granite::vision::parse_encv(cmd, vpath, opath, vo, why) || !granite::vision::read_video(vpath, vo, v, why)) failed = true;
        else {
            std::vector<float> patches, rows;
            granite::vision::patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, patches);
            const int groups = v.groups(), nx = v.canvas.w / 32, ny = v.canvas.h / 32;
            const size_t per = patches.size() / (size_t) groups;
            std::FILE* fo = std::fopen(opath.c_str(), "wb");
            if (!fo) fail("cannot write " + opath);
            for (int gi = 0; !failed && gi < groups; ++gi) {
                const std::vector<float> part(patches.begin() + (ptrdiff_t) (gi * per), patches.begin() + (ptrdiff_t) ((gi + 1) * per));
                const granite::model::Result er = session().encode_patches(part, v.canvas.w, v.canvas.h, rows);
                if (!er.ok()) fail(er.message);
                else if (!write_record(fo, rows, nx * ny, {nx, ny})) fail("short write to " + opath);
            }
            if (!close_file(fo) && !failed) fail("short write to " + opath);
            if (!failed)
                replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " +
                                  std::to_string(ms_since(te)) + " " +
                                  granite::vision::times_text(granite::vision::group_times(v.indices, v.fps)));
        }
    } else {
        std::istringstream in(cmd);
        std::string word;
        in >> word;
        std::vector<std::string> words;
        while (in >> word) words.push_back(word);
        if (words.empty() || words.size() % 2 != 0) fail("expected: ENC <image> <out> [<image> <out> ...]");
        for (size_t i = 0; i < words.size() && !failed; i += 2) {
            std::ifstream f(words[i], std::ios::binary);
            const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            std::vector<float> rows;
            int rows_n = 0;
            granite::model::ImageGrid grid;
            const auto te = Clock::now();
            const granite::model::Result er = bytes.empty() ? granite::model::Result{granite::model::Status::Error, "cannot read the image " + words[i]}
                                                           : session().encode_image(bytes.data(), bytes.size(), rows, rows_n, grid);
            if (!er.ok()) { fail(er.message); break; }
            std::FILE* fo = std::fopen(words[i + 1].c_str(), "wb");
            const bool written = fo && write_record(fo, rows, rows_n, grid);
            if (!close_file(fo) || !written) { fail("cannot write " + words[i + 1]); break; }
            replies.push_back("ENC OK " + std::to_string(rows_n) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) + " " +
                              std::to_string(ms_since(te)));
        }
    }
    session().images_done();
    if (failed) std::fputs(("ENC " + granite::protocol::error_line(why)).c_str(), stdout);
    else for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
}

}  // namespace

int run_session(CommonOptions& o, granite::core::ModelFile& file, const granite::model::ModelAdapter& adapter,
                granite::model::Started& started) {
    std::string err;
    SessionRuntime runtime(o, file, err, started);
    runtime.pre_ = adapter.pretokenizer();
    return runtime.execute();
}

}  // namespace granite::program::serve
