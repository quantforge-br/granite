// include/granite/models/mistral5/basinkv.hpp - BasinKV for the sparse MQA: the leading positions' cache rows stay on
// the card, the rest lie in pinned host memory, and a call fetches the rows its selection reads that the card does not
// hold (basin_clock.cuh). A page is one position's row of one layer, because the indexer selects single positions. The
// rows, the selection and the order the attention takes them in are those of a cache wholly on the card, so are its bits:
// a call's selection is rewritten as places in the card's rows and the attention runs unchanged.
#pragma once

#include "granite/kernels/basin_clock.cuh"
#include "granite/models/mistral5/kernels.hpp"

namespace granite::models::mistral5 {

constexpr int kBasinBanks = 4;          ///< a position's bank is its remainder
constexpr int kBasinBank = 32768;       ///< a bank's slots
constexpr int kBasinSlots = kBasinBanks * kBasinBank;
constexpr int kBasinHot = 65536;        ///< positions a card keeps whole, at most
constexpr int kBasinTopK = 2048;        ///< the keys a row selects
static_assert(kRows * kBasinTopK <= kBasinBank, "a window's rows fit whatever they select");

struct BasinKV {
    granite::kernels::BasinClock clock;   ///< a page: layer * ctx + position
    /// The card's rows, kv_row_bytes each: positions 0 .. hot - 1 with their layers side by side, then the slots.
    uint8_t* rows = nullptr;
    /// Mapped host memory: position p's rows, its layers side by side, at host + (p - hot) * stride().
    uint8_t* host = nullptr;
    int layers = 0, ctx = 0;
    int hot = 0;                          ///< positions kept whole; ctx: nothing is paged
    KvFmt fmt = KvFmt::Fp8;

    /// The positions a context keeps whole. A call that pages has every row past the selection's size, so at least a
    /// chunk's rows and a selection stay.
    static int hot_of(int64_t ctx, int chunk) {
        const int64_t half = ctx / 2 < kBasinHot ? ctx / 2 : kBasinHot;
        return (int) (half < chunk + kBasinTopK ? ctx : half);
    }
    GRANITE_BASIN_BOTH int64_t stride() const { return (int64_t) layers * (int64_t) kv_row_bytes(fmt); }
    size_t device_bytes() const { return (size_t) hot * stride() + (hot < ctx ? kBasinSlots * kv_row_bytes(fmt) : 0); }
    size_t host_bytes() const { return (size_t) (ctx - hot) * stride(); }
    /// Whether a call whose last row is at end - 1 reads or writes past the resident positions.
    bool paged(int64_t end) const { return end > hot; }
    /// Whether every page a call at `end` can want has a slot, whatever its rows select.
    bool holds(int64_t end) const { return end - hot <= kBasinSlots; }
};

/// Empties the cache: no page past the resident positions is on the card.
void basin_reset(const BasinKV& b, void* stream);
/// The rows at pos[0 .. rows) of a layer were written: their slots hold what was there before.
void basin_written(const BasinKV& b, int layer, const int32_t* pos, int rows, void* stream);
/// counts[r]: the pages row r selects in each bank, then those of them row r - 1 does not. Row 0 has no row before it.
struct BasinCount {
    int32_t all[kBasinBanks], fresh[kBasinBanks];
};
void basin_count(const BasinKV& b, const int32_t* sel, int rows, BasinCount* counts, void* stream);
/// The rows from `first` on that one basin_gather may take: the pages of the rows together are at most the first row's and
/// what each later one adds to the row before it.
int basin_take(const BasinCount* counts, int first, int rows);
/// Brings the pages of sel [rows][kBasinTopK] to the card and writes where each selected row is, in rows of
/// kv_row_bytes from b.rows, to `at` (the shape of sel). The places hold until the next call on the stream.
void basin_gather(const BasinKV& b, int layer, const int32_t* sel, int rows, int32_t* at, void* stream);

}  // namespace granite::models::mistral5
