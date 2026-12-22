// src/models/inkling2/drafter.hpp - the drafter of an Inkling 2 model, DSpark (dspark.hpp) or DFlash 2 (dflash2.hpp), behind
// one set of calls: the model holds a DrafterWeights, each session a DraftHook. Both kinds read the same features of the
// target through the same tap.
#pragma once

#include "models/inkling2/dflash2.hpp"
#include "models/inkling2/dspark.hpp"

#include <memory>

namespace granite::models::inkling2 {

/// One of the two.
struct DrafterWeights {
    std::unique_ptr<DsparkWeights> dspark;
    std::unique_ptr<Dflash2Weights> dflash2;
    /// Once the start's reads have landed (DsparkWeights::finish).
    model::Result finish(const void* head, const void* embedding, bool embed_q8, const float* embed_norm, void* stream);
};

/// The drafter of `pack` (its own or --drafter's) queued onto `reads`; `out` stays null without one.
model::Result drafter_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<DrafterWeights>& out);
/// The device bytes a session's drafter takes for `context` positions, the shared tap aside.
uint64_t drafter_session_bytes(const Pack& pack, int64_t context);

/// What a session holds of the drafter: DsparkHook's calls, forwarded to the hook of the model's kind.
class DraftHook {
public:
    using PromptScratch = DsparkHook::PromptScratch;
    bool init(const DrafterWeights* w, const Geometry& g, int64_t context, int tap_rows, float* tap, const std::string& dump, int peer,
              uint64_t peer_keep, std::string& err) {
        if (w && w->dflash2) return f_.init(w->dflash2.get(), g, tap_rows, tap, dump, err);
        return s_.init(w ? w->dspark.get() : nullptr, g, context, tap_rows, tap, dump, peer, peer_keep, err);
    }
    bool on() const { return f_.on() || s_.on(); }
    int slot_of_visit(int visit) const { return f_.on() ? f_.slot_of_visit(visit) : s_.slot_of_visit(visit); }
    float* tap(int slot) const { return f_.on() ? f_.tap(slot) : s_.tap(slot); }
    void commit(const int32_t* pos_d, int rows, void* stream, int row0 = 0) {
        f_.on() ? f_.commit(pos_d, rows, stream, row0) : s_.commit(pos_d, rows, stream, row0);
    }
    void commit_prompt(const int32_t* pos_d, int rows, granite::prefill::mmq::Context& mmq, const PromptScratch& s, void* stream) {
        f_.on() ? f_.commit_prompt(pos_d, rows, mmq, s, stream) : s_.commit_prompt(pos_d, rows, mmq, s, stream);
    }
    void note(int64_t pos0, int rows) { f_.on() ? f_.note(pos0, rows) : s_.note(pos0, rows); }
    model::Result draft_begin(int32_t anchor, int64_t pos, int n, void* stream) {
        return f_.on() ? f_.draft_begin(anchor, pos, n, stream) : s_.draft_begin(anchor, pos, n, stream);
    }
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const model::ModelSession::DraftNeed& need, void* stream) {
        return f_.on() ? f_.draft_end(ids, conf, max_n, n, stream) : s_.draft_end(ids, conf, max_n, n, need, stream);
    }
    size_t running_bytes() const { return f_.on() ? f_.running_bytes() : s_.running_bytes(); }
    void running_regions(core::RunningState& st) const { f_.on() ? f_.running_regions(st) : s_.running_regions(st); }
    // DFlash 2 keeps no layer's every position: it has no cells
    size_t cells_bytes(int64_t positions) const { return f_.on() ? 0 : s_.cells_bytes(positions); }
    bool save_cells(std::vector<core::ConversationKv>& kv, int64_t positions, void* stream) const {
        return f_.on() || s_.save_cells(kv, positions, stream);
    }
    bool restore_cells(const std::vector<core::ConversationKv>& kv, size_t& at, int64_t positions, void* stream) {
        return f_.on() || s_.restore_cells(kv, at, positions, stream);
    }

private:
    DsparkHook s_;
    Dflash2Hook f_;
};

}  // namespace granite::models::inkling2
