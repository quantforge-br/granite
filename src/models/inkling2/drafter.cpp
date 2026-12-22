// src/models/inkling2/drafter.cpp - which drafter an Inkling 2 model has (see drafter.hpp).
#include "models/inkling2/drafter.hpp"

namespace granite::models::inkling2 {

model::Result DrafterWeights::finish(const void* head, const void* embedding, bool embed_q8, const float* embed_norm, void* stream) {
    return dflash2 ? dflash2->finish(head, embedding, embed_q8, embed_norm, stream)
                   : dspark->finish(head, embedding, embed_q8, embed_norm, stream);
}

model::Result drafter_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<DrafterWeights>& out) {
    out.reset();
    auto w = std::make_unique<DrafterWeights>();
    const model::Result r = pack.dflash2.present ? dflash2_plan(pack, reads, file, device, w->dflash2)
                                                 : dspark_plan(pack, reads, file, device, w->dspark);
    if (r.ok() && (w->dflash2 || w->dspark)) out = std::move(w);
    return r;
}

uint64_t drafter_session_bytes(const Pack& pack, int64_t context) {
    return pack.dflash2.present ? dflash2_session_bytes(pack) : dspark_session_bytes(pack, context);
}

}  // namespace granite::models::inkling2
