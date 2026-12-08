// include/granite/models/qwen4exp/kernels/native_router.hpp - the routed experts' selection: softmax over the experts'
// logits, the top kTopK of kExperts, the picked probabilities renormalised to sum to one.
#pragma once

#include "granite/models/qwen4exp/kernels/resident_plan.hpp"

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

// Pinned CUDA topk-moe contract per token: softmax of finite F32 logits, top k, no selection bias, the k weights
// divided by their sum clamped below at 2^-14. Equal computed probabilities select the lower expert index. Built for
// the model's kExperts and kTopK with normalisation (native_router_supported); anything else throws. Spans four-byte
// aligned, outputs disjoint from each other and the input, explicit stream, no allocation or synchronization.
bool native_router_supported(int64_t n_expert, int64_t k);
/// n_tok rows at once (logits [n, n_expert], ids/weights [n, k]); a row's outputs do not depend on the rows beside it.
/// `norm` must be true (the model renormalises its picks).
void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream,
                         bool norm = true);
/// Where native_router_plan writes the plan of a window whose routed experts are all resident (resident_plan's
/// arguments without `skip`: an expert not in VRAM empties the plan and sets *plan_err).
struct ResidentPlanArgs {
    const int32_t* res = nullptr;   ///< the layer's residency table [n_expert]: slot or -1
    int n_expert = 0;
    const uint8_t* cache_base = nullptr;
    const unsigned long long* slot_off = nullptr;
    long long blob = 0;
    int32_t* plan = nullptr;
    long long capx = 0;
    uint32_t* plan_err = nullptr;
};
/// native_router_multi followed by resident_plan over its n_tok * k entries, in one launch with the same outputs
/// (n_tok * k at most kRoutePlanMax).
inline constexpr int kRoutePlanMax = 1024;
void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm,
                        const ResidentPlanArgs& plan, void* stream);

}  // namespace granite::models::qwen4exp::kernels
