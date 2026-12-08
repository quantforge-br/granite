// include/granite/models/qwen4exp/kernels/gdn_commit.hpp - the verify window's GDN commit as the decode loop schedules it.
//
// The commit replays a window's first n_keep rows into the GDN state (gdn_window.hpp).  Here its items are claimed from
// device counters, so the commit graph on its own stream, the next window's first node (the finisher) and the layers
// committed lazily beside a later window share one epoch's items.  Everything that varies per window (n_keep, the
// epoch) is read from device memory, so every launch can be captured.
#pragma once

#include "granite/kernels/gdn_window.hpp"

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

using granite::kernels::GdnCommitLayers;

/// Counters of the commit's claimed items, two sets used by epoch parity (claim, done, started, pre; one line each), then
/// the newest epoch, the last epoch a finisher finished and the lazy layers' claims.  Zeroed once (then
/// gdn_commit_lazy_none); a set and the lazy claims are reset by the begin kernel of the epoch that uses them.
struct CommitCtl {
    uint32_t w[32 * 11];
};

/// The commit epoch's start: reads the epoch (> 0) from `epoch` (device memory, or the device alias of mapped memory),
/// resets that epoch's counter set, publishes `started` and writes the epoch to `begun` (mapped memory the host polls).
void gdn_commit_begin(CommitCtl* ctl, const int32_t* epoch, uint32_t* begun, void* stream);
/// gdn_commit_layers with its items claimed from the epoch's counter, so another grid can take items too.  Block 0
/// publishes `pre` on entry: the work stream-ordered before this launch is complete.
void gdn_commit_layers_dyn(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks = 32);
/// The first node of a verify window.  With the newest epoch not yet finished (its begin kernel has run: the host
/// checks `begun` before launching the window) the blocks claim the epoch's remaining items, then wait until all are
/// done and `pre` is published, and the epoch is marked finished; otherwise every block returns.  Each wait is bounded:
/// past it the wait writes its code to `abort` (a sticky device word, unless already set; null: none) and falls
/// through, and once `abort` is set every wait that has run for a millisecond falls through.
void gdn_commit_finish(const GdnCommitLayers& a, CommitCtl* ctl, unsigned long long* abort, void* stream, int blocks);
/// The newest epoch's commit of the layers in `a` (as gdn_commit_layers), its items claimed in order from the epoch's
/// lazy counter: every item of the first `must_layers` not claimed yet, then further ones while *stop != stop_value
/// (device word; null: none).  A launch after the epoch's earlier ones finds their items done.
void gdn_commit_lazy(const GdnCommitLayers& a, CommitCtl* ctl, int must_layers, const uint32_t* stop,
                     uint32_t stop_value, void* stream, int blocks);
/// The lazy counter of a new CommitCtl: nothing owed until the first begin kernel.
bool gdn_commit_lazy_none(CommitCtl* ctl);

}  // namespace granite::models::qwen4exp::kernels
