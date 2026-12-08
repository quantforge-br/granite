// include/granite/models/qwen4exp/kernels/resident_plan.hpp - the routed experts' group plan built on the device when
// every expert a window routes to is resident in VRAM.
#pragma once

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

/// Threads of the block that builds a plan (one an expert, two entries each in its scan).
inline constexpr int kResidentPlanMax = 1024;
/// The routed entries (rows x top-k) one plan takes.
inline constexpr int kResidentPlanEntries = 2048;
/// The experts a plan can name (an expert id in ten bits).
inline constexpr int kResidentPlanExperts = 1024;
/// Entries of one expert group: a plan splits an expert that more entries route to into several groups of one blob.
inline constexpr int kGroupMaxEntries = 8;

/// One group's plan of n_entries = rows x k routed entries (ids, row-major [row][k]), built on the device when every
/// entry's expert is resident (res_layer[expert] >= 0, its slot): the layout
///   counts[4] | start[capx + 1] | dst[capx] | tok[capx] | pad to an even word | ptr (u64)[capx] | ptr2 | start2
/// (`capx` entries; ptr at word ((4 + (capx + 1) + 2 capx) + 1) & ~1, start2 at that + 4 capx), counts {groups,
/// n_entries, 0}.  Groups follow the order of their experts' first entries, an expert's entries keep their order and
/// an expert of more than kGroupMaxEntries entries takes several groups; group g's blob is
/// cache_base + (slot_off ? slot_off[slot] : slot * blob), entry e reads token tok[e] = dst[e] / k and writes row dst[e].
/// *skip = ring when the plan is built, else 0. Without `skip`, an entry whose expert is not resident leaves the plan
/// empty (counts zero) and sets *plan_err (mapped host memory, optional) to 1.  Explicit stream, no allocation.
void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err = nullptr);

}  // namespace granite::models::qwen4exp::kernels
