// src/models/qwen4exp/kernels/gsq_prompt_tiles.cu - the tile kernels of the routed experts' prompt products, one a
// weight format (gsq_prompt.cuh).
#include "gsq_prompt.cuh"

namespace granite::models::qwen4exp::kernels::gsq_prompt {

template<int TY> void launch_tiles(const TileArgs& a, unsigned grid_columns, cudaStream_t s) {
    const unsigned groups = (unsigned) ((a.row_tiles + a.group - 1) / a.group);
    tile_kernel<TY><<<dim3(groups, grid_columns), dim3(32, kWarps), kSharedBytes<TY>, s>>>(a);
}

template<int TY> bool warm_tiles() {
    return cudaFuncSetAttribute(tile_kernel<TY>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes<TY>) == cudaSuccess;
}

#define GSQ_PROMPT_TILES(TY)                                                             \
    template void launch_tiles<TY>(const TileArgs&, unsigned, cudaStream_t);             \
    template bool warm_tiles<TY>()
GSQ_PROMPT_TILES(kIq1M);
GSQ_PROMPT_TILES(kIq2Xxs);
GSQ_PROMPT_TILES(kIq2Xs);
GSQ_PROMPT_TILES(kIq2S);
GSQ_PROMPT_TILES(kIq3Xxs);
GSQ_PROMPT_TILES(kIq3S);
#undef GSQ_PROMPT_TILES

}  // namespace granite::models::qwen4exp::kernels::gsq_prompt
