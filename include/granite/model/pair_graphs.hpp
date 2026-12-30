// include/granite/model/pair_graphs.hpp - the graphs of the windows of a session on two cards: a window's launches by its shape,
// captured on both cards' streams at once and replayed.
//
// A kernel starts sooner after the one before it in a graph than on a stream. The driver keeps memory for a graph (some MiB
// of each card), so a session holds a number of shapes and the least recently used goes. The body that is captured only
// launches, with arguments that its shape decides (core/graph.hpp).
#pragma once

#include "granite/core/graph.hpp"
#include "granite/log.hpp"
#include "granite/model/batch_window.hpp"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace granite::model {

class PairGraphs {
public:
    using Shape = std::vector<uint64_t>;   ///< whatever the launches' arguments depend on
    /// A window's launches in order: a graph a card each.
    using Parts = std::vector<std::array<core::CapturedGraph, 2>>;
    struct Card {
        int device = 0;
        cudaStream_t stream = nullptr;
    };

    double once = 0;   ///< ms that went into capturing since the session last set it to 0 (ModelSession::once_ms)

    /// For `shapes` shapes; `log_tag` names the session, for as long as this lives.
    void init(const std::array<Card, 2>& cards, size_t shapes, const char* log_tag) {
        cards_ = cards;
        graphs_ = GraphLru<Parts>(shapes);
        tag_ = log_tag;
    }

    /// The graphs of `shape`, null when its window runs `body` directly: the first one does, which also loads its kernels, the
    /// second is captured, and none is after the driver had no memory for one.
    template <class Fn>
    const Parts* ready(const Shape& shape, Fn&& body) {
        const Parts* of = graphs_.find(shape);
        if (!of && room_ && !direct_.insert(shape).second) {
            const auto from = std::chrono::steady_clock::now();
            of = capture(shape, body);
            once += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        }
        return of;
    }
    /// The graphs on both cards, queued.
    void launch(const Parts& parts) {
        for (const auto& part : parts)
            each([&](int i, std::string& err) { return part[(size_t) i].launch(cards_[(size_t) i].stream, err); });
    }
    /// The window of `shape`, from its graphs or by `body`.
    template <class Fn>
    void replay(const Shape& shape, Fn&& body) {
        if (const Parts* of = ready(shape, body)) launch(*of);
        else body();
    }
    /// From within a body: what it launches from here on is another part when the body is being captured. A card starts a graph
    /// when all of it has been submitted, so it works on a first part while the rest is on its way.
    void cut() {
        if (!recording_) return;
        close_part();
        begin_part();
    }

private:
    // Each card in turn, its device current; the first card's is current after.
    template <class Fn>
    void each(Fn&& f) {
        std::string err;
        for (int i : {1, 0}) {
            if (const cudaError_t e = cudaSetDevice(cards_[(size_t) i].device); e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
            if (!f(i, err)) throw std::runtime_error("a window's graph: " + err);
        }
    }
    void begin_part() {
        recording_->emplace_back();
        each([&](int i, std::string& err) { return recording_->back()[(size_t) i].begin(cards_[(size_t) i].stream, err); });
    }
    void close_part() {
        each([&](int i, std::string& err) { return recording_->back()[(size_t) i].close(cards_[(size_t) i].stream, err); });
    }
    // Both cards' graphs of `body` at once: every stream is closed before a graph is built.
    template <class Fn>
    const Parts* capture(const Shape& shape, Fn&& body) {
        Parts made;
        recording_ = &made;
        try {
            begin_part();
            body();
            close_part();
        } catch (...) {
            recording_ = nullptr;
            each([&](int i, std::string&) {   // of a stream that records nothing: an error, and no graph
                cudaGraph_t dropped = nullptr;
                cudaStreamEndCapture(cards_[(size_t) i].stream, &dropped);
                if (dropped) cudaGraphDestroy(dropped);
                return true;
            });
            throw;
        }
        recording_ = nullptr;
        std::string why;
        for (auto& part : made)
            each([&](int i, std::string&) {
                room_ = room_ && part[(size_t) i].build(why);
                return true;
            });
        if (room_) return &graphs_.insert(shape, std::move(made));
        log::warn(tag_, "%s: windows of new shapes run without graphs", why.c_str());
        return nullptr;
    }

    std::array<Card, 2> cards_;
    const char* tag_ = "";
    GraphLru<Parts> graphs_{0};
    std::set<Shape> direct_;       // shapes that have run once
    bool room_ = true;             // for more graphs
    Parts* recording_ = nullptr;   // the capture under way
};

}  // namespace granite::model
