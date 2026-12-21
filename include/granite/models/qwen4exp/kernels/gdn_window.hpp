// include/granite/models/qwen4exp/kernels/gdn_window.hpp - the gated delta-net (GDN) block of a decode window, and its commit.
//
//   dec_gdn_rec_split  conv1d + SiLU + q/k L2 norm, the alpha/beta gates and the delta-rule recurrence over the window
//                      from the untouched state; writes the raw (pre-norm) output
//   dec_gdn_rec_norm   the gated RMS norm of that output, y = rms_norm(o) * gamma * sigmoid(z), and the q8_1 of y
//   dec_gdn_gates      the alpha/beta gates of a window's rows alone, the values the recurrence computes
//   gdn_commit_layers  once acceptance is known: the first n_keep rows replayed into the state and conv history
//
// A window never writes the recurrent state, so a rejected draft never touches it and nothing is snapshotted.  The one
// exception is a one-row window told its row is kept (single_in_place): it writes the state after the row where it read
// it, and its commit is the conv history alone (conv_only), the same bits as the replay.  Each row
// runs the same operations on the same values in the same order whatever the window's width, so a row's outputs do not
// depend on T or its column, and the commit leaves the state the window's recurrence reached after the kept rows.
//
// Geometry: state size 128, conv kernel 4; key and value heads and the block width are the model's.  State layout
// [S rows][h_v][S cols] fp32, then the conv history [C][3]; value head h meets key head h % h_k.
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::models::qwen4exp::kernels {

constexpr int kDecMaxT = 8;          // rows of one window (and of one commit's kept rows)
constexpr int kDecBatchRows = 256;   // rows one dec_gdn_gates call takes

struct DecRecArgs {
    const float* state = nullptr;    // [S rows][h_v][S cols] fp32, then the conv history [C][3]
    const float* qkv = nullptr;      // raw projections, token t at qkv + t * C
    const float* conv_w = nullptr;   // [C][4]
    const float* x = nullptr;        // the block input (fp32), token t at x + t * n_embd
    const uint16_t* w_alpha = nullptr;   // bf16 [h_v][n_embd]
    const uint16_t* w_beta = nullptr;
    const float* dt = nullptr;       // [h_v]
    const float* ssm_a = nullptr;    // [h_v]
    const float* z = nullptr;        // token t at z + t * h_v * S
    const float* gamma = nullptr;    // [S]
    float* h = nullptr;              // conv output (q/k normalized), token t at h + t * C
    float* gate = nullptr;           // token t at gate + t * h_v
    float* beta = nullptr;
    float* o = nullptr;              // the raw (pre-norm) output, token t at o + t * h_v * S
    float* y = nullptr;              // optional fp32 output of the norm, laid out as o
    void* yq = nullptr;              // q8_1 of the norm's output, token t at block t * h_v * S / 32
    int C = 0, n_embd = 0, h_k = 0, h_v = 0;
    float eps = 0.0f;
    // a window of one row whose row is kept writes the state after it back where it read it (dec_gdn_rec_split; wider
    // windows ignore it): the commit of that row, bitwise, then GdnCommitLayers::conv_only
    bool single_in_place = false;
};

/// The block widths the window kernels are built for.
bool dec_gdn_rec_supported(int n_embd);
/// The gates of rows [0, n_tok) and every value head: alpha [n_tok][h_v] at `gates`, then beta.  Reads a.x, a.w_alpha,
/// a.w_beta, a.dt, a.ssm_a only.
void dec_gdn_gates(const DecRecArgs& a, int n_tok, float* gates, void* stream);
/// The recurrence of tokens [0, n_tok) from the untouched state (n_tok <= kDecMaxT); four blocks per value head, each a
/// quarter of the state's columns.  Writes a.h, a.gate, a.beta (the commit's inputs) and a.o, and with a.single_in_place
/// and one row the state after it; never reads z, so the z projection can run beside it.
void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream);
/// The gated RMS norm of a.o with a.z and a.gamma: writes a.yq (and a.y when set).  a.o may alias a.y.
void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream);

/// n_layers consecutive GDN layers' commits (layer l's state at state + l * state_stride, its conv history right after
/// the S x h_v x S state; h / qkv at l * h_stride, gate / beta at l * gb_stride): the conv history and the state replayed
/// over the first *n_keep rows (at most kDecMaxT), from the rows dec_gdn_rec_split stored and the raw qkv rows.
struct GdnCommitLayers {
    float* state = nullptr;
    const float *h = nullptr, *qkv = nullptr, *gate = nullptr, *beta = nullptr;
    size_t state_stride = 0, h_stride = 0, gb_stride = 0;
    int C = 0, h_k = 0, h_v = 0, n_layers = 0;
    const int32_t* n_keep = nullptr;
    int conv_only = 0;   // the conv history alone: the state was written in place by its window (single_in_place)
    // the scheduled commits (claimed items): layer l's word at in_place[l], nonzero when its window already wrote the
    // state and conv history after its rows, its items then passing; null: none did
    const int32_t* in_place = nullptr;
};
/// From `blocks` persistent blocks (grid-stride); each loads its next item while the current one runs.
void gdn_commit_layers(const GdnCommitLayers& a, void* stream, int blocks = 32);

}  // namespace granite::models::qwen4exp::kernels
