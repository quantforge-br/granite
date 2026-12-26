// include/granite/core/graph.hpp - one captured CUDA graph and its replay.
//
// A graph re-reads the buffers its kernels were given at every replay, but not the kernels' arguments: what changes from
// one replay to the next (a position, a page-table base, a token id) is data in a device buffer, never an argument.
// Every buffer the captured launches touch is allocated before the capture and stays where it is.
#pragma once

#include <cstddef>
#include <string>

#include <cuda_runtime.h>

namespace granite::core {

/// One recorded graph.  Move-only: it owns a `cudaGraphExec_t`, and two owners would double-destroy.
class CapturedGraph {
public:
    CapturedGraph() = default;
    ~CapturedGraph() { reset(); }
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    CapturedGraph(CapturedGraph&& o) noexcept { *this = std::move(o); }
    CapturedGraph& operator=(CapturedGraph&& o) noexcept;

    /// Start recording everything the caller launches into `stream`.
    bool begin(void* stream, std::string& err);

    /// Stop recording and instantiate.  A capture that produced ZERO nodes is
    /// reported as an error: it means the body did nothing, which is a wiring mistake and NOT an empty graph
    /// to be replayed happily forever.
    bool end(void* stream, std::string& err) { return close(stream, err) && build(err); }
    /// Its two halves, for streams a thread records at the same time: every one is closed before a graph is built.
    bool close(void* stream, std::string& err);
    bool build(std::string& err);

    /// Replay.  Does not synchronise.
    bool launch(void* stream, std::string& err) const;

    size_t nodes() const { return nodes_; }
    bool valid() const { return exec_ != nullptr; }

private:
    void reset();
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    size_t nodes_ = 0;
};

}  // namespace granite::core
