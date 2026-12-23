// tests/kernels/native_expert_layout_test.cpp - the native experts' row bytes and blob layout against ggml's row sizes,
// for every type of the table and for the types outside it.
#include "granite/ggml/ggml.h"
#include "granite/kernels/native_expert_layout.hpp"

#include <cstdio>
#include <initializer_list>

namespace k = granite::kernels;

namespace {

constexpr int kBf16 = 30;   // ggml's extracted table has no BF16
int g_fail = 0;

void check(bool ok, const char* what, int gu, int up, int down) {
    if (ok) return;
    std::printf("FAIL: %s (gate %d, up %d, down %d)\n", what, gu, up, down);
    ++g_fail;
}

size_t want_row(int t, int64_t n) { return t == kBf16 ? (size_t) n * 2 : ggml_row_size((ggml_type) t, n); }

void check_layout(int gu, int up, int down, int64_t n_embd, int64_t n_ff) {
    const k::NativeExpertLayout L = k::native_expert_layout(gu, down, n_embd, n_ff, 0.0f, up);
    const int u = up < 0 ? gu : up;
    const size_t g_row = want_row(gu, n_embd), u_row = want_row(u, n_embd), d_row = want_row(down, n_ff);
    const size_t tail = gu == GGML_TYPE_NVFP4 ? 16 : 0;
    check(L.gu_type == gu && L.up_type == u && L.d_type == down, "types", gu, up, down);
    check(L.n_embd == n_embd && L.n_ff == n_ff, "widths", gu, up, down);
    check(L.gu_row == g_row && L.up_row == u_row && L.d_row == d_row, "row bytes", gu, up, down);
    check(L.up_off == (size_t) n_ff * g_row, "up offset", gu, up, down);
    check(L.down_off == (size_t) n_ff * (g_row + u_row), "down offset", gu, up, down);
    check(L.bytes == (size_t) n_ff * (g_row + u_row) + (size_t) n_embd * d_row + tail, "blob bytes", gu, up, down);
}

}  // namespace

int main() {
    int known = 0;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const bool listed = k::native_block(t).bytes > 0;
        // the activation blocks and the types ggml's table lacks have no rows here
        const bool want = t == kBf16 || (ggml_row_size((ggml_type) t, 256) > 0 && t != GGML_TYPE_Q8_1 && t != GGML_TYPE_Q8_K);
        check(listed == want, "listed types", t, t, t);
        for (int64_t n : {256, 512, 2048, 2304})
            check(k::iq_row_bytes(t, n) == (want ? want_row(t, n) : 0), "iq_row_bytes", t, t, t);
        known += listed;
    }
    check(k::iq_row_bytes(-1, 256) == 0 && k::iq_row_bytes(GGML_TYPE_COUNT, 256) == 0, "unknown types", -1, -1, -1);
    for (const k::NativeBlock& g : k::kNativeBlocks)
        for (const k::NativeBlock& d : k::kNativeBlocks) {
            check_layout(g.type, -1, d.type, 2048, 512);
            check_layout(g.type, -1, d.type, 2048, 256);
            check_layout(g.type, d.type, d.type, 2304, 1280);
        }
    std::printf("native_expert_layout: %d types, %d failures\n", known, g_fail);
    return g_fail ? 1 : 0;
}
