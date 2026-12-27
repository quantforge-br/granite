// include/granite/models/mistral5/kernels.hpp - the Mistral 5 kernels: the wide residual (three fp32 streams, each block
// reading a sigmoid-weighted sum of them and writing its update back with a retention), the gated DeltaProduct mixer
// (causal convolution, three Householder steps a token over an fp32 state, the gated group norm), the sparse MQA (cache
// rows, the FP8 indexer, its top-k, the attention over the chosen keys) and the glue between the products.
//
// Every activation is fp32 rows ([rows][width], row-major) and every pointer device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them: the kernels that
// run a window's rows and a prompt chunk's rows are the same, and each row reduces in its own fixed order. `stream` may be
// null.
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::models::mistral5 {

constexpr int kRows = 16;            ///< rows of a decode window
constexpr int kBatchCap = 128;       ///< rows of a batch window (every running slot's window side by side) at most
constexpr int kStreams = 3;          ///< residual streams
constexpr int kSdsaHeadDim = 256;    ///< the sparse attention's head width (keys and values)
constexpr int kSdsaMaxHeads = 16;    ///< its query heads
constexpr int kIdxDim = 128;         ///< the indexer's head width
constexpr int kIdxMaxHeads = 8;      ///< its heads at most
constexpr int kGdpK = 128;           ///< the DeltaProduct's key width
constexpr int kGdpV = 64;            ///< its value width
constexpr int kGdpMaxN = 4;          ///< its Householder steps a token at most

// ---- the wide residual ------------------------------------------------------------------------------------------------

/// The tokens' BF16 rows in two places, those from `split` on in the second. A kernel may read either from another card's memory
/// or the host's.
struct TokenTable {
    const uint16_t* part[2] = {};
    int split = 0;
};
/// streams[r][s] = table[tokens[r]] widened, for every stream s.
void embed_streams(const TokenTable& table, const int32_t* tokens, int rows, int width, float* streams, void* stream);
/// out[r] = table[tokens[r]] widened.
void embed_rows(const TokenTable& table, const int32_t* tokens, int rows, int width, float* out, void* stream);
/// streams[r][s] = x[r] for every stream s.
void replicate_streams(const float* x, int rows, int width, float* streams, void* stream);
/// Activations as int8: a row's groups of 128 values each under one scale, the largest magnitude over 127 with 16
/// significant bits. A group is 32 words of four values in the order the products' threads read them.
struct I8Rows {
    uint32_t* q = nullptr;   ///< [rows][width / 4]
    float* s = nullptr;      ///< [rows][width / 128]
    /// The rows from `row` on.
    I8Rows from(int64_t row, int width) const { return {q + row * (width / 4), s + row * (width / 128)}; }
};
/// A read of the streams through a norm: rms(sum_s sigmoid(logit[s]) streams[r][s]) * norm into `out`, and into `out_b`
/// rounded to BF16 (the bits of bf16_rows of out) and into `out_i` as int8 (those of i8_rows); any may be null.
struct StreamRead {
    const float* logit = nullptr;
    const float* norm = nullptr;
    float* out = nullptr;
    uint16_t* out_b = nullptr;
    I8Rows out_i = {};
};
/// A window's exchange inside the kernel that reads its rows, on low-latency words (granite/kernels/peer_exchange.hpp): the
/// rows are the card's share of them, and the kernel adds the other card's. [rows][width / 2] words, all empty before.
struct LlShare {
    uint32_t* out = nullptr;     ///< the other card's memory
    uint32_t* in = nullptr;
    uint32_t* abort = nullptr;
};
/// A chunk's rows that are a sum of both cards' parts, each part as FP16: the card's own and the other one's.
struct HalfShare {
    const uint16_t *own = nullptr, *other = nullptr;
};
/// Where rows go: FP32, or FP16 as the card's part of such a sum.
struct RowsOut {
    float* y = nullptr;
    uint16_t* half = nullptr;
    RowsOut(float* y) : y(y) {}
    RowsOut(uint16_t* half) : half(half) {}
    RowsOut from(int64_t i) const { return half ? RowsOut(half + i) : RowsOut(y + i); }
};
/// A sublayer's write, then up to two reads: with `write`, streams[r][s] = streams[r][s] (1 - max_forget
/// sigmoid(-retain[s])) + 2 sigmoid(write[s]) (update[r] + update2[r]) (update2 may be null); then reads[0..n_reads)
/// of the streams as written. Rows of up to 4,096 values, a multiple of 128. With `share`, `update` is the card's part of a window's
/// sum; with `halves`, a chunk's sum takes its place.
void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream,
                 const float* edit = nullptr, const LlShare& share = {}, const HalfShare& halves = {});

// ---- glue -------------------------------------------------------------------------------------------------------------

/// relu(cap tanh(x / cap))^2 over n values (the squared ReLU of the dense MLP and the shared expert) into y, and into
/// yb rounded to BF16 (the bits of bf16_rows of y) and yi as int8 (those of i8_rows); any may be null. n: a multiple of 128.
void relu2(const float* x, float* y, uint16_t* yb, const I8Rows& yi, int64_t n, float cap, void* stream);
/// out[r] = sum_j w[r][j] e[r * k + j] (j in slot order): a card's part of the routed experts' weighted latent sum.
void latent_sum(const float* e, const float* w, int rows, int k, int width, RowsOut out, void* stream);
/// out[r] = rms(x[r]) * norm of both cards' latent sums x, as int8; latent_norm_window makes the card's sum itself (latent_sum's
/// arguments) and adds the other card's through `share`, to the same bits. Rows of up to 1,024 values, a multiple of 128.
void latent_norm(const HalfShare& x, const float* norm, float eps, int rows, int width, const I8Rows& out, void* stream);
void latent_norm_window(const float* e, const float* w, int rows, int k, int width, const LlShare& share, const float* norm,
                        float eps, const I8Rows& out, void* stream);
/// y = a + b over n values.
void add(const float* a, const float* b, float* y, int64_t n, void* stream);
/// lo[i] = bf16(x[i] - hi[i]) in place over hi[i] = bf16(x[i]): x's BF16 split hi + lo (about 16 significant bits), for
/// products of FP32 rows on the BF16 tensor cores at near-FP32 precision.
void bf16_lo(const float* x, uint16_t* hi_lo, int64_t n, void* stream);
/// out[r] = [rms(e[r]) * we | rms(h[r]) * wh]: the MTP block's input before its projection (e, h of `width` values).
void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream);

// ---- the tensor-core products -------------------------------------------------------------------------------------------

/// y[i] = x[i] rounded to BF16 (nearest even), n values: the activations mxfp8_mmvq reads.
void bf16_rows(const float* x, uint16_t* y, int64_t n, void* stream);
/// y[c][r] = W[r] . x[c] for `cols` columns of BF16 activations (x is [cols][k]) against `n` MXFP8 rows of `k` values
/// (k a multiple of 128, n of 16), on tensor cores with exact weights and fp32 accumulation; column c's outputs start
/// at y + c * ld (ld 0: n). A column's bits do not depend on the other columns or on how many there are, nor a row's
/// on the rows beside it.
void mxfp8_mmvq(const void* w, const uint16_t* x, RowsOut y, int k, int n, int cols, void* stream, int64_t ld = 0);
/// x's rows of `width` values (a multiple of 128) as int8.
void i8_rows(const float* x, const I8Rows& y, int rows, int width, void* stream);
void i8_from_bf16(const uint16_t* x, const I8Rows& y, int rows, int width, void* stream);
/// MXFP6 rows: a row's block of 128 values is 4 UE8M0 scales, then a 24-byte group of 32 E2M3 codes for each. A group is four
/// little-endian 32-bit words, then four 16-bit ones; word t and half t together hold, from the low bits, the six-bit codes of
/// the group's values 4 t to 4 t + 3 and 16 + 4 t to 19 + 4 t.
constexpr int kMxfp6Type = 1002;   ///< the layout as a pack's tensor type
/// Puts `n` such rows (a multiple of 16) of `k` values in the order mx6_mmvq reads, in place; `scratch` holds as many bytes.
void mx6_order(void* w, int k, int64_t n, void* scratch, void* stream);
/// y[c][r] = W[r] . x[c] against `n` MXFP6 rows of `k` values in mx6_order's order (a range of them starts at a multiple of 16), with
/// exact sums a block of 128 values. A column's bits do not depend on the other columns nor on how many there are.
void mx6_mmvq(const void* w, const I8Rows& x, RowsOut y, int k, int n, int cols, void* stream, int64_t ld = 0);
/// relu2 of mx6_mmvq's product as int8, to the same bits; `n` a multiple of 128, `scratch` [cols][n].
void mx6_relu2(const void* w, const I8Rows& x, const I8Rows& y, int k, int n, int cols, float cap, float* scratch, void* stream);
/// The same with `n` rows of int8 weights that w8_order made of BF16 ones, a row's blocks of 128 values rounded as i8_rows does.
void w8_mmvq(const void* w, const I8Rows& x, RowsOut y, int k, int n, int cols, void* stream);
size_t w8_bytes(int k, int64_t n);
void w8_order(const uint16_t* w, void* out, int k, int64_t n, void* stream);
/// Puts `n` BF16 rows (a multiple of 16) of `k` values (of 64) in the order bf16_mmv reads, in place; `scratch` holds as many bytes.
void bf16_order(uint16_t* w, int k, int64_t n, void* scratch, void* stream);
/// y[c][r] = W[r] . x[c] against `n` BF16 rows of `k` values, up to 3072, in bf16_order's order (a range of them starts at a multiple
/// of 16), exact products added in fp32. A column's bits do not depend on the other columns nor on how many there are.
void bf16_mmv(const uint16_t* w, const uint16_t* x, float* y, int k, int n, int cols, void* stream, int64_t ld = 0);
/// The products of `cols` columns with several matrices of `k` values a row in one launch, each the bits of its bf16_mmv: `rows`
/// rows w times x into y.
struct Bf16Part {
    const uint16_t *w = nullptr, *x = nullptr;
    float* y = nullptr;
    int64_t rows = 0;
};
constexpr int kBf16Parts = 2;
void bf16_mmv_parts(const Bf16Part (&parts)[kBf16Parts], int k, int cols, void* stream);

// ---- the routed experts -------------------------------------------------------------------------------------------------

/// The bytes of a 256-value block of an expert's rows, by ggml's type: IQ2_XXS, IQ3_XXS, IQ3_S or IQ2_S (0: another).
constexpr int expert_block_bytes(int type) { return type == 16 ? 66 : type == 18 ? 98 : type == 21 ? 110 : type == 22 ? 82 : 0; }
/// Whether expert_rows reads up rows (else down rows) of ggml's type `type`: the formats the GSQ-RCO IQ3_S pack has there.
constexpr bool expert_format(int type, bool up) { return type == 18 || type == 21 || type == (up ? 16 : 22); }
/// Puts the blocks of `n` matrices of `rows` rows (a multiple of 16) of `width` values, `stride` bytes apart from `first` on (both
/// multiples of 16), from ggml's order into the one expert_rows reads, in place: once, after they are loaded. The memory is the
/// card's or mapped.
void expert_order(void* first, int64_t stride, int n, int rows, int width, int type, void* stream);
constexpr int kPlanAhead = 8;   ///< the groups of a call moe_plan records (rec_blobs, rec_n) for a read-ahead
/// The grouped expert kernel's plan from the router's choices: group g is an expert on the card (its blob at blobs[e], a
/// device address; 0 when it is not on the card) and its entries are the (row, slot) pairs that chose it, in any order;
/// an entry writes row r * k + slot of the output. A pair whose expert is not on the card is left out (the caller
/// supplies its row). ptr [k rows], start [k rows + 2], n_groups [1], dst and tok [k rows]. n_expert <= 512, k rows <= 40960.
/// With `tally` [n_expert], each expert on the card adds its pairs to its entry (the console's expert map); with
/// `rec_blobs` [kPlanAhead] and `rec_n`, the first groups' blobs are recorded. A programmatic dependent (pdl.hpp).
void moe_plan(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* blobs, unsigned long long* ptr,
              int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, void* stream, uint32_t* tally = nullptr,
              unsigned long long* rec_blobs = nullptr, int32_t* rec_n = nullptr);
/// What stands between the router and the experts, in one launch: the rows' choice of experts and their latents as int8, the bits of
/// router_select (sigmoid gates, 512 experts) and i8_rows; and with `done`, for a window's rows, moe_plan's groups of them, a
/// group's pairs in the rows' order.
struct RouteArgs {
    const float *rows = nullptr, *bias = nullptr;     ///< [rows][512 + width], a row's router scores, then its latent; [512]
    const unsigned long long* blobs = nullptr;        ///< moe_plan's
    int k = 0, width = 0;                             ///< a row's experts, 16 at most; at most 2,048 values, a multiple of 128
    float scale = 1;                                  ///< multiplies the normed weights
    int32_t* ids = nullptr;                           ///< [rows][k]
    float* weights = nullptr;                         ///< [rows][k]
    I8Rows x;                                         ///< the latents
    unsigned long long* ptr = nullptr;                ///< the plan: moe_plan's
    int32_t *start = nullptr, *n_groups = nullptr, *dst = nullptr, *tok = nullptr;
    uint32_t* done = nullptr;                         ///< [1], 0 before a call and after it: a stream's own
};
void route_rows(const RouteArgs& a, int rows, void* stream);
/// A moe_plan of (row, slot) pairs over a layer's experts: group g is the blob at ptr[g] (the card's n_ff up rows of n_embd
/// values, then n_embd down rows of n_ff values, their blocks in expert_order's order) with entries start[g] .. start[g + 1); entry e
/// reads row tok[e] and writes output row dst[e]. `groups` bounds the plan's group count (n_groups, on the card).
struct ExpertRun {
    const unsigned long long* ptr = nullptr;
    const int32_t *start = nullptr, *n_groups = nullptr, *tok = nullptr, *dst = nullptr;
    int groups = 0, entries = 0;      ///< at most
    int n_embd = 0, n_ff = 0;
    int up_type = 0, down_type = 0;   ///< the layer's formats, by ggml's type (expert_format)
    float cap = 0;                ///< the squared ReLU's clamp
};
/// out[dst[e]] = down relu(cap tanh(up x[tok[e]] / cap))^2 for every entry, on tensor cores with exact weights: x
/// [rows][n_embd], `hidden` [entries][n_ff] of scratch, out [.][n_embd] fp32. An entry's bits do not depend on the plan's
/// other entries.
void expert_rows(const ExpertRun& r, const I8Rows& x, const I8Rows& hidden, float* out, void* stream);

// ---- the gated DeltaProduct ---------------------------------------------------------------------------------------------

/// The shapes of one DeltaProduct layer.
struct GdpShape {
    int heads = 24, n = 3;    ///< heads, Householder steps a token
    int conv = 4;             ///< the causal convolution's taps
    int q_cols() const { return heads * kGdpK; }
    int k_cols() const { return heads * n * kGdpK; }
    int v_cols() const { return heads * n * kGdpV; }
    int conv_cols() const { return q_cols() + k_cols() + v_cols(); }
    int out_cols() const { return heads * kGdpV; }
};
/// The causal depthwise convolution of the projection's first conv_cols() columns (row r at proj + r * ld) and SiLU,
/// into out [rows][conv_cols]: each channel over its last `conv` inputs, the ones before the call from `state`
/// ([conv - 1][conv_cols], oldest first, left as it is). w is [conv_cols][conv]. With `in_copy`, the rows' inputs are
/// also copied there ([rows][conv_cols]).
void gdp_conv(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s, float* out,
              float* in_copy, void* stream);
/// The convolution states of `layers` layers (`in_stride` floats apart in `in`, conv_cols() rows of `ld` floats; the states
/// one after another) moved on by `rows` inputs.
void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream);
/// The rows' scan inputs made ready in place: in `conv` (gdp_conv's output) each head's q and each step's k L2-normed (a
/// 1e-6 floor under the squared norm); in `ab` (rows `ld_ab` apart) the decay input of head h to its decay
/// exp(-exp(a_log[h]) softplus(ab[r][h] + dt_bias[h])) and the
/// step inputs ab[r][heads + h * n + j] to their betas sigmoid(.). Run once a row, before any scan of it.
void gdp_prep(float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s,
              void* stream);
/// gdp_conv (with `in_copy`) and gdp_prep of the rows in one launch, the same bits.
void gdp_conv_prep(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                   float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                   void* stream);
/// The recurrence over the call's rows in order from `state` (fp32 [heads][kGdpV][kGdpK]), the state after the last row
/// into `state_out` (it may be `state`): each row decays the state by its decay, then for each step j moves it toward v_j
/// along k_j by beta_j; the row's output is state . q / sqrt(kGdpK) into out [rows][heads][kGdpV] (null: none). conv and
/// ab as gdp_prep leaves them.
void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
              const GdpShape& s, float* out, void* stream);
/// The DeltaProduct of a prompt chunk's rows: gdp_conv_prep and gdp_scan, the recurrence in blocks of 16 rows on the tensor
/// cores. The state stays in fp32; the products take BF16 vectors and the state rounded to BF16, so the values are gdp_scan's
/// up to that rounding. `in` and `ab` as projected; the history is left as it is. `scratch`: gdp_prompt_bytes.
struct GdpPrompt {
    const float *in = nullptr, *ab = nullptr;
    int64_t ld = 0, ld_ab = 0;
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr;
    const float *hist = nullptr, *state = nullptr;
    float* state_out = nullptr;   ///< it may be `state`
    float* out = nullptr;         ///< [rows][heads][kGdpV]
};
void gdp_prompt(const GdpPrompt& a, int rows, const GdpShape& s, void* scratch, void* stream);
size_t gdp_prompt_bytes(int rows, const GdpShape& s);
/// The DeltaProduct of a window's rows (kRows at most) in one launch, the bits of gdp_conv_prep, gdp_scan and gdp_conv_commit
/// one after another, from states and histories into others apart from them. `in` is the projection (its first conv_cols()
/// columns), `ab` the decay and step inputs as projected. Several layers at once (`layers`, without outputs): each its own
/// rows, `in_stride` and `ab_stride` floats apart, its states and histories one after another as gdp_conv_commit's.
struct GdpLayer {
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr;
};
constexpr int kGdpLayers = 32;
struct GdpWindow {
    const float *in = nullptr, *ab = nullptr;
    int64_t ld = 0, ld_ab = 0, in_stride = 0, ab_stride = 0;
    const float *state = nullptr, *hist = nullptr;
    float *state_out = nullptr, *hist_out = nullptr;
    float* out = nullptr;   ///< [rows][heads][kGdpV]
    int rows = 0, heads = 0;
    GdpLayer layer[kGdpLayers];
};
void gdp_window(const GdpWindow& a, int layers, const GdpShape& s, void* stream);
/// A batch window's segment: its rows (row0 .. row0 + rows of the window) and its session's DeltaProduct buffers (layer 0's;
/// GdpOff adds a layer's offset, the same for every session).
struct GdpSeg {
    const float* conv_state = nullptr;   // the convolution histories
    float *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;   // the window's records
    const float* state = nullptr;        // the kept states
    float* state_win = nullptr;          // the window's final states
    int row0 = 0, rows = 0;
};
struct GdpOff {
    int64_t conv_state = 0, rec = 0, ab = 0, state = 0;
};
/// gdp_conv_prep of a batch window's `rows` rows (proj and ab_in the window's rows), each segment's on its session's
/// history into its records (the prepared decays and betas into rec_ab): each row the bits of its own window's.
void gdp_conv_prep_segs(const float* proj, int64_t ld, const float* w, int rows, const GdpShape& s, const float* ab_in,
                        int64_t ld_ab, const float* a_log, const float* dt_bias, const GdpSeg* segs, int nseg, const GdpOff& off,
                        void* stream);
/// gdp_scan of each segment's records from its kept state into its window's state, its rows' outputs into out at row0.
void gdp_scan_segs(int64_t ld_ab, const GdpShape& s, float* out, const GdpSeg* segs, int nseg, const GdpOff& off, void* stream);
/// rms(x[r][h] * silu(gate[r][h])) * w[h] per head of kGdpV values (the gated group norm, eps) into y, and into yb
/// rounded to BF16 (the bits of bf16_rows of y) and yi as int8 (those of i8_rows); any may be null. Gate rows `ld` apart,
/// the heads an even number.
void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, uint16_t* yb, const I8Rows& yi, void* stream);

// ---- the sparse MQA ---------------------------------------------------------------------------------------------------

/// A cache row's format: the release's FP8 (E4M3 codes, a power-of-two scale per 128 values), int8 (an absmax/127 scale per
/// 128 values), or BF16 (the MTP block's).
enum class KvFmt : int { Fp8 = 0, Int8 = 1, Bf16 = 2 };
/// Bytes of one cached position: key then value, 256 values each, then 4 fp32 scales (key's two, value's two) unless BF16.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr size_t kv_row_bytes(KvFmt f) { return f == KvFmt::Bf16 ? 4 * (size_t) kSdsaHeadDim : 2 * (size_t) kSdsaHeadDim + 16; }
/// Bytes of one indexer key: 128 E4M3 codes and an fp32 power-of-two scale.
constexpr size_t kIdxRowBytes = kIdxDim + 4;

/// One SDSA layer's caches: rows by position.
struct SdsaCache {
    uint8_t* kv = nullptr;       ///< position p's row at kv + p * kv_stride()
    uint8_t* idx = nullptr;      ///< position p's indexer key at idx + p * idx_stride()
    KvFmt fmt = KvFmt::Fp8;
    /// The cell stride: a position's cells of every cache side by side in one range (core::PooledKv::add_cells), each
    /// cache's rows `cs` bytes apart; 0: each cache's rows packed on their own.
    int64_t cs = 0;
    /// Optional indexer-only stride. This lets the indexer use a contiguous key table while
    /// the KV rows retain the conversation cache's interleaved layout.
    int64_t idx_cs = 0;
    /// BasinKV (basinkv.hpp): the rows of positions `near` on go to `far` + (p - near) * kv_stride() instead, mapped host
    /// memory. `near` 0: every row is at kv.
    uint8_t* far = nullptr;
    int64_t near = 0;
};
constexpr int64_t kv_stride(const SdsaCache& c) { return c.cs ? c.cs : (int64_t) kv_row_bytes(c.fmt); }
constexpr int64_t idx_stride(const SdsaCache& c) { return c.idx_cs ? c.idx_cs : (c.cs ? c.cs : (int64_t) kIdxRowBytes); }

/// The rows' keys and values (k, v: 256 values each at row r * ld) into their positions' cache rows, on either side of
/// `near`.
void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream);

/// The indexer's inputs of the rows: k = layernorm(kw[r][0..128)) (weights, biases, eps) to the positions' indexer rows;
/// q (rows of `heads` x kIdxDim, from the q product) rounded per (row, head) to E4M3 with a power-of-two scale into qf
/// [rows][heads][kIdxDim] (the codes' values), and the head weights qw[r][h] = kw[r][kIdxDim + h] * scale(r, h) *
/// head_scale. kw rows `ld_kw` apart.
void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream);
/// Each row's scores over keys 0..pos[r]: sum_h qw[r][h] relu(qf[r][h] . key) * key scale, into scores [rows][ld], each
/// held to +-1e37 and a NaN at -1e37.
/// Only rows whose pos[r] + 1 exceeds top_k are scored; past a row's last key its scores are scratch. `max_keys` bounds
/// pos[r] + 1 (the grid), ld is a multiple of 4.
void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream);
/// Each scored row's top_k keys (the larger score first; the lower position wins a tie) into sel [rows][top_k], in
/// position order, of scores idx_scores wrote; sel of a row with at most top_k keys is left as it is. `max_keys` bounds pos[r] + 1. A long row among few
/// is sifted by several blocks first, with the same result as one block.
void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream);
/// Bytes of scratch for idx_topk with at most `rows` rows and `max_keys` keys: the lists of a long row's blocks.
size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys);
/// Bytes of attention scratch for `rows` rows attending to at most top_k of at most `max_keys` keys.
size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys);
/// Each row's attention over its keys (sel's top_k when pos[r] + 1 > top_k, else 0..pos[r]): q [rows][heads][256] at
/// `ld_q` floats a row, scores q . k * scale, softmax in fp32, into out [rows][heads][256]. The keys go in fixed chunks,
/// each a block, merged in order by a second kernel. With `row_kv` (device [rows]) row r reads its keys and values at
/// row_kv[r] (c's format and stride), not at c.kv: the rows of several conversations in one launch, each as alone.
void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv = nullptr);
/// The same attention for a prompt chunk's rows: a block per row over all its keys in one online softmax (the same tiles,
/// no chunk split), no scratch.
void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream);

// ---- the drafter's steps between its products ----------------------------------------------------------------------------
// A card makes half of every row's values, from its products' and its own half of the row before. A product reads whole rows: the
// kernel that makes them leaves its half on both cards and ends once it has taken the other card's.

/// The rows a product takes, [rows][width] on each card: BF16, or int8 without `half`. The width is a multiple of 256, 8192 at most.
struct DraftRows {
    uint16_t* half = nullptr;
    I8Rows ints = {};
    int width = 0, card = 0;   ///< this card makes the values from card * width / 2 on
    LlShare share = {};        ///< draft_share_words(width) a row
};
constexpr int64_t draft_share_words(int64_t width) { return 16 + width / 4; }
/// The dynamic convolution of a block's rows, x[-1] = 0: conv(x)[t][c] = sum over o in 0 .. 3 of
/// (base[o][c] + dyn[t][o * groups + c / group]) * x[t - o][c]. A card has the dyn of its half's groups. `ld` is a row of dyn's,
/// group a multiple of 4.
struct DraftConv {
    const float *base = nullptr, *dyn = nullptr;
    int64_t ld = 0;
    int group = 0;
};
/// out = conv(x), x [rows][width] of which the card's half is read.
void draft_conv_in(const DraftConv& c, const float* x, const DraftRows& out, int rows, void* stream);
/// resid += conv(y) (without y the residual stays), then out = rms(resid) * norm and the card's half of it in fp32 in x (may be
/// null). y, resid, x [rows][width], the card's half of each.
void draft_conv_out(const DraftConv& c, const float* y, float* resid, const float* norm, float eps, float* x, const DraftRows& out, int rows, void* stream);
/// out = silu(gate) * up of gu [rows][gate, up], each the card's half of the values.
void draft_swiglu(const float* gu, const DraftRows& out, int rows, void* stream);
/// The attention of a block's rows over the rings of keys and values, position p in cell p % cells. Row r, at position pos + r,
/// reads the last `window` positions, from `floor` on, up to its own if causal, else up to the block's last. Both numbers are read
/// on the card. `heads` and `kv_heads` are the card's, with their queries, keys and values.
constexpr int kDraftCells = 18432;                   ///< a ring's cells at most
struct DraftAttn {
    const float* q = nullptr;                        ///< [rows][heads][128]
    const uint16_t *k = nullptr, *v = nullptr;       ///< FP16 [cells][kv_heads][128]
    const int32_t *pos = nullptr, *floor = nullptr;
    int rows = 0, heads = 0, kv_heads = 0;
    int cells = 0, window = 0;                       ///< cells: a multiple of 64, the window and the block at least
    bool causal = false;
    DraftRows out;                                   ///< of both cards' heads
};
size_t draft_attn_scratch_bytes(int rows, int heads, int kv_heads, int cells);
void draft_attn(const DraftAttn& a, void* scratch, void* stream);

/// The likeliest tokens of a block's rows without the head's whole product: a screen by the signs of its weights, then the exact
/// products (mx6_mmvq's bits) of what passes. A token that belongs in a row's `top` is missed now and then, about one in fifty of
/// the 32 likeliest and none of the first in 8,000 rows: for drafts, not for the model's own picks.
struct DraftPick {
    int32_t id;      ///< -1: none
    float logit;
};
constexpr int kDraftPicks = 32;    ///< a row's tokens at most
constexpr int kDraftPassed = 192;   ///< a row's tokens that take their exact product, a card
struct DraftScreen {
    const void *signs = nullptr, *head = nullptr;   ///< draft_signs' table of the head's MXFP6 rows, and the rows in mx6_order's order
    int rows = 0, first = 0;                        ///< the card's tokens, from `first` on
};
/// Whether a head of `rows` tokens a card and `width` values can be screened.
bool draft_screen_takes(int64_t rows, int64_t width);
size_t draft_signs_bytes(int rows);
void draft_signs(const void* head, int rows, void* signs, void* stream);
size_t draft_screen_scratch_bytes(int rows);   ///< of eight columns, which a launch takes at most
/// The card's tokens that pass, with their logits, in no order: out [cols][kDraftPassed].
void draft_screen(const DraftScreen& d, const I8Rows& x, int cols, DraftPick* out, void* scratch, void* stream);
/// out[c * ld ..]: the best `top` tokens of column c among draft_screen's and `other`'s ([cols][kDraftPicks], another card's; may
/// be null), likeliest first.
void draft_pick(const DraftPick* passed, const DraftPick* other, int cols, int top, DraftPick* out, int64_t ld, void* stream);

// ---- [vision] the image encoder's glue (its products run on cuBLAS). Rows are patches in raster order of the patch grid.

/// The planar picture [3][gy * patch][gx * patch] as patch rows [gy * gx][3 * patch * patch] (channel, row, column).
void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream);
/// rms(x[r]) * w (eps) rounded to BF16: x [rows][n] fp32, out [rows][n] BF16 (as uint16_t).
void v_rms_bf16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream);
/// The fused q|k|v product [rows][3 * heads * hd] to BF16 q, k, v [rows][heads * hd], q and k rotated by the 2D rotary
/// table: a row at grid (y, x) of a grid `gx` wide turns pair i (values 2i, 2i + 1) of a head by y * f(2i) when
/// i < hd / 4, else by x * f(2(i - hd / 4) + 1), f(m) = theta^(-2m / hd).
void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                void* stream);
/// Softmax of each of `rows` rows of n fp32 scores to BF16 probabilities.
void v_softmax_bf16(const float* s, int64_t rows, int n, uint16_t* p, void* stream);
/// silu(gu[r][0..f)) * gu[r][f..2f) to BF16 [rows][f].
void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream);
/// The 2x2 merge's input: rows [gy * gx][w] (BF16) to [(gy / 2) * (gx / 2)][w * 4], a merged row holding each channel's
/// four patches (dy, dx) in order, as F.unfold lays them.
void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream);
/// gelu (tanh form) of fp32 rows to BF16.
void v_gelu_bf16(const float* x, int64_t count, uint16_t* out, void* stream);

}  // namespace granite::models::mistral5
