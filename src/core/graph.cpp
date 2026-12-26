// src/core/graph.cpp - see include/granite/core/graph.hpp.
#include "granite/core/graph.hpp"

namespace granite::core {
namespace {

/// Fills `err` from the CUDA runtime, naming the call that failed.  A bare "invalid argument" with no call
/// site is the least useful error this API can produce and the easiest to avoid.
bool fail(std::string& err, const char* what, cudaError_t e) {
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

CapturedGraph& CapturedGraph::operator=(CapturedGraph&& o) noexcept {
    if (this != &o) {
        reset();
        graph_ = o.graph_;
        exec_ = o.exec_;
        nodes_ = o.nodes_;
        o.graph_ = nullptr;
        o.exec_ = nullptr;
        o.nodes_ = 0;
    }
    return *this;
}

void CapturedGraph::reset() {
    if (exec_) { cudaGraphExecDestroy(exec_); exec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
    nodes_ = 0;
}

bool CapturedGraph::begin(void* stream, std::string& err) {
    if (graph_ || exec_) { err = "begin: this CapturedGraph is already recorded"; return false; }
    const cudaError_t e = cudaStreamBeginCapture((cudaStream_t) stream, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) return fail(err, "cudaStreamBeginCapture", e);
    return true;
}

bool CapturedGraph::close(void* stream, std::string& err) {
    cudaError_t e = cudaStreamEndCapture((cudaStream_t) stream, &graph_);
    if (e != cudaSuccess) { graph_ = nullptr; return fail(err, "cudaStreamEndCapture", e); }

    nodes_ = 0;
    e = cudaGraphGetNodes(graph_, nullptr, &nodes_);
    if (e != cudaSuccess) return fail(err, "cudaGraphGetNodes", e);
    // A capture that recorded NOTHING is a wiring mistake, and a graph that replays nothing produces no error
    // and no output - the silent kind of failure this project keeps paying for.
    if (nodes_ == 0) { err = "end: the capture recorded ZERO nodes - the body launched nothing"; reset(); return false; }
    return true;
}

bool CapturedGraph::build(std::string& err) {
    const cudaError_t e = cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0);
    if (e != cudaSuccess) return fail(err, "cudaGraphInstantiate", e);
    return true;
}

bool CapturedGraph::launch(void* stream, std::string& err) const {
    if (!exec_) { err = "launch: not recorded"; return false; }
    const cudaError_t e = cudaGraphLaunch(exec_, (cudaStream_t) stream);
    if (e != cudaSuccess) return fail(err, "cudaGraphLaunch", e);
    return true;
}

}  // namespace granite::core
