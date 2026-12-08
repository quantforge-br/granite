// src/models/qwen4exp/kernels/resident_plan.cu - resident_plan's launch (resident_plan.hpp).
#include "granite/models/qwen4exp/kernels/resident_plan.hpp"
#include "resident_plan.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp::kernels {
namespace {

__global__ void __launch_bounds__(kResidentPlanMax) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                         const int32_t* __restrict__ res, int n_expert,
                                                                         const uint8_t* cache_base,
                                                                         const unsigned long long* slot_off, long long blob,
                                                                         int32_t* __restrict__ pl, long long capx,
                                                                         uint32_t* skip, uint32_t ring,
                                                                         volatile uint32_t* plan_err) {
    resident_plan_block((int) threadIdx.x, ids, n, k, res, n_expert, cache_base, slot_off, blob, pl, capx, skip, ring,
                        plan_err);
}

}  // namespace

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err) {
    if (!stream || !ids || !res_layer || !plan || k < 1 || n_entries < 1 || n_entries > capx)
        throw std::invalid_argument("resident_plan: a stream, ids, a residency table and a plan of capx >= entries");
    resident_plan_kernel<<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert,
                                                                           cache_base, slot_off, blob, plan, capx, skip,
                                                                           ring, plan_err);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("resident_plan: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::qwen4exp::kernels
