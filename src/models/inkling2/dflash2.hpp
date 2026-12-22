// src/models/inkling2/dflash2.hpp - Inkling 2's DFlash 2 drafter (incoai/Inkling-2-Mini-DFlash2 as
// tools/convert/inkling2_dflash2.py writes it, --drafter): five dense layers over a block of the anchor and seven mask rows,
// reading context keys and values made from the target's features, then the target's head and a candidate selector that
// walks one path through each row's likeliest tokens. The reference is the checkpoint's SGLang patch
// (srt/models/dflash.py, inkling2.py); mistral5 and qwen4exp have their own ports of the same family.
//
// What the target leaves (the tap) is DSpark's: for every position it runs, the inputs of its visits 5, 23 and 41 and its
// final normed state. Every row of every forward goes in (commit), accepted or not: a block overwrites the cells of the
// positions it covers, so a rejected row's are never read.
//
//   context   c = rms(fc [f0 | f1 | f2 | f3]) * hidden_norm. Position p's keys and values in layer l: k = rope(rms_head(k_l c)
//             * k_norm_l, p), v = v_l c (the block's own k and v projections), into the layer's ring at cell p % (window + 64).
//   block     anchor `a` (the target's pick, not yet run) at position p, rows p .. p + 7: the target's normed embedding of
//             a, then of the mask token seven times. Each layer, around its attention and again around its MLP: y = rms(x) *
//             norm; d = conv y (four groups-wide columns a row); u = dconv(y, d[0 : 2g], base[0]); the half's products of u;
//             x += dconv(out, d[2g : 4g], base[1]), dconv(z, e, b)[t] = (b0 + e0[t]) z[t] + (b1 + e1[t]) z[t - 1] by channel
//             group (z[-1] = 0). The attention: 32 query and 8 key/value heads of 128, q and k normed per head and rotated
//             (NeoX, theta 1e4); the block's keys and values go to the ring; it is not causal: row t reads
//             [p + t - window + 1, p + 8). The MLP: down(silu(gate) * up).
//   drafts    rows 1 .. 7: h = rms(x) * norm; raw = the target's head over every token, each row's 16 likeliest (found by the
//             head's 2-bit copy, scored exactly: dflash2_shortlist); s = selector h (rank 256); dflash2_path walks one token a
//             row from the anchor: score = 30 tanh((raw + pred[prev] . s * succ[cand]) / 30).
//
// Numerics: the matrices are BF16 rounded to Q8_0 as they load; the block's are then rounded on to NVFP4 planes and run on
// the window gemm over bf16 rows; the context's fc, k and v stay Q8_0 over q8_1 rows; the head is the target's Q8_0 head;
// the selector's codebooks stay BF16; norms, convolutions, attention and the selector are fp32. A draft only changes the
// speed: the target verifies every row.
#pragma once

#include "granite/core/conversation_cache.hpp"
#include "granite/core/loader.hpp"
#include "granite/kernels/window_gemm.hpp"
#include "granite/model/adapter.hpp"
#include "granite/models/inkling2/dflash2_kernels.hpp"
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace granite::models::inkling2 {

constexpr int kDfMats = 9;               ///< a layer's block products in NVFP4 planes: q k v o gate up down conv_a conv_f

struct Dflash2Layer {
    void* mat[kDfMats] = {};             ///< NVFP4 planes (Q8_0 until finish()), in kDfMats' order
    float* fp4_scale = nullptr;          ///< the planes' FP32 scales [kDfMats]
    void* kv_ctx = nullptr;              ///< Q8_0 [2 KV][width]: the context's keys' rows, then its values'
    float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    float *base_a = nullptr, *base_f = nullptr;   ///< [2][2][width]: each convolution's two taps
};

/// The drafter's weights on the main card, and what it reads of the target's.
class Dflash2Weights {
public:
    ~Dflash2Weights();
    /// DsparkWeights::finish's arguments, after the start's reads have landed: the block's products rounded to NVFP4 planes,
    /// the head's 2-bit copy packed and the mask token's row made.
    model::Result finish(const void* head, const void* embedding, bool embed_q8, const float* embed_norm, void* stream);
    uint64_t bytes() const { return bytes_; }
    DsHead head_args() const;

    Dflash2Geometry geo;
    int n_vocab = 0;
    std::vector<Dflash2Layer> layer;
    void* fc = nullptr;                  ///< Q8_0 [width][kDfContext]
    float *hidden_norm = nullptr, *norm = nullptr;
    void* sel = nullptr;                 ///< NVFP4 planes [rank][width] (Q8_0 until finish())
    float* sel_scale = nullptr;
    uint16_t *pred = nullptr, *succ = nullptr;   ///< BF16 [n_vocab][rank]
    float* mask = nullptr;               ///< the mask token's normed embedding
    void* head_sc = nullptr;             ///< the head's 2-bit copy (dspark_screen_pack)
    const void* head = nullptr;          ///< the target's Q8_0 head [n_vocab][width]
    const void* embedding = nullptr;     ///< the target's embedding rows: BF16, or Q8_0 (embed_q8)
    bool embed_q8 = false;
    const float* embed_norm = nullptr;

private:
    friend model::Result dflash2_plan(const Pack&, core::LoadPlan&, int, int, std::unique_ptr<Dflash2Weights>&);
    void* dev(uint64_t bytes, bool& ok);
    std::vector<void*> allocs_;
    uint64_t bytes_ = 0;
    bool finished_ = false;
};

/// The pack's DFlash 2 drafter queued onto `reads` (file `file`, device `device`, the current one). An error when it is one
/// this engine does not run.
model::Result dflash2_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<Dflash2Weights>& out);

/// The device bytes a session's drafter takes, the shared tap (dspark_tap_bytes) aside; the context's length does not matter.
uint64_t dflash2_session_bytes(const Pack& pack);

/// A session's device buffers for the drafter, in one allocation.
struct Dflash2Bufs {
    // a commit's rows
    float *join = nullptr, *ctx = nullptr, *ctxn = nullptr, *kv = nullptr;
    void *xq_join = nullptr, *xq_ctx = nullptr;   ///< q8_1 rows of join and of the normed context
    int32_t *pos3 = nullptr, *bounds = nullptr;
    uint16_t* rings = nullptr;           ///< fp16 [layers][k, v][cells][kv heads][head width]
    // the block
    int32_t *meta = nullptr, *pos3b = nullptr;   ///< its anchor and first position; its positions [block][3]
    float *x = nullptr, *xn = nullptr, *u = nullptr, *tmp = nullptr, *dyn = nullptr;
    float *q = nullptr, *qr = nullptr, *kb = nullptr, *vb = nullptr, *attn = nullptr, *att_scr = nullptr;
    void *act_a = nullptr, *act_h = nullptr;   ///< the window gemm's bf16 rows: a product's input, SwiGLU's output
    float* ws_partial = nullptr;
    int32_t* ws_tickets = nullptr;
    // the drafts
    void* hq = nullptr;                  ///< q8_1 rows of the draft rows
    float *approx = nullptr, *raw = nullptr, *selh = nullptr, *conf = nullptr;
    int32_t *cand = nullptr, *ids = nullptr;
};

/// What a session holds of the drafter: DsparkHook's calls over the same tap (dspark.hpp says what each does). Everything
/// runs on the main card.
class Dflash2Hook {
public:
    ~Dflash2Hook();
    /// `dump` (--diag-dump's directory, may be empty): every committed run's features and the first blocks' outputs go to
    /// dflash2.bin there in order (tools/inkling2_dflash2_ref.py replays them against the checkpoint).
    bool init(const Dflash2Weights* w, const Geometry& g, int tap_rows, float* tap, const std::string& dump, std::string& err);
    bool on() const { return w_ != nullptr; }
    int slot_of_visit(int visit) const;
    float* tap(int slot) const { return tap_ + (size_t) slot * tap_rows_ * kWidth; }
    void commit(const int32_t* pos_d, int rows, void* stream, int row0 = 0);
    void commit_prompt(const int32_t* pos_d, int rows, granite::prefill::mmq::Context& mmq, const DsparkHook::PromptScratch& s,
                       void* stream);
    void note(int64_t pos0, int rows);
    model::Result draft_begin(int32_t anchor, int64_t pos, int n, void* stream);
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream);
    /// Conversations: the rings are running state; no layer keeps every position.
    size_t running_bytes() const;
    void running_regions(core::RunningState& st) const;

private:
    void stage(int k, int n, cudaStream_t s);
    bool stage_graph(int k, int n, cudaStream_t s);
    uint16_t* ring(int l, int kv) const;
    void dump_block(int n);
    const Dflash2Weights* w_ = nullptr;
    void* arena_ = nullptr;
    Dflash2Bufs b_;
    granite::kernels::wgemm::Workspace ws_;
    std::vector<int> slot_;              ///< by visit
    int tap_rows_ = 0;
    float* tap_ = nullptr;
    int32_t *meta_h_ = nullptr, *ids_h_ = nullptr;   ///< pinned: meta's words, the drafts, their chances
    float* conf_h_ = nullptr;
    int64_t cap_ = 0;                    ///< a ring's cells
    std::vector<cudaGraphExec_t> g_stage_;           ///< by layer
    cudaGraphExec_t g_drafts_[kDfBlock] = {};        ///< the last stage, by drafts
    bool graphs_ = true;
    int64_t lo_ = 0, hi_ = 0;            ///< positions [lo_, hi_) have their context in the rings
    int pending_ = 0;                    ///< drafts of the block in flight
    std::FILE* dump_ = nullptr;
    int dumped_ = 0;
};

}  // namespace granite::models::inkling2
