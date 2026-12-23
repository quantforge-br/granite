// src/models/qwen4exp/pack_test.cpp - the Qwen4-35B-A3B pack as open_pack reads it: the geometry, every int8-row
// projection a layer needs at its shape, the head, the E4M3 hyper-connection matrices, the experts' runs and the gguf
// tensors, each inside the file. Skipped (77) without the pack.
#include "granite/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/pack.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>

using namespace granite::models::qwen4exp;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

static void want_i8(const Pack& p, uint64_t file_bytes, const std::string& name, int in, int out) {
    const I8Matrix* m = p.i8(name);
    if (m == nullptr) {
        std::printf("FAIL: %s is not in dense_i8\n", name.c_str());
        ++g_fail;
        return;
    }
    if (m->in != in || m->out != out) {
        std::printf("FAIL: %s is [%d][%d], want [%d][%d]\n", name.c_str(), m->out, m->in, out, in);
        ++g_fail;
    }
    CHECK(m->scales == m->codes + (uint64_t) in * out);
    CHECK(m->scales + (uint64_t) out * 4 <= file_bytes);
}

int main(int argc, char** argv) {
    if (argc < 2 || !std::ifstream(argv[1]).good()) {
        std::printf("no pack at %s: skipped\n", argc < 2 ? "(none given)" : argv[1]);
        return 77;
    }
    Pack p;
    std::string err;
    if (!open_pack(argv[1], p, err)) {
        std::printf("FAIL: open_pack: %s\n", err.c_str());
        return 1;
    }
    std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
    const uint64_t file_bytes = (uint64_t) f.tellg();
    const Geometry& g = p.geo;
    CHECK(g.n_layers == kLayers && g.n_embd == kA3b.embd && g.n_vocab == kVocab);
    CHECK(g.n_head == kA3b.heads && g.n_head_kv == kKvHeads && g.head_dim == kHeadDim);
    CHECK(g.ssm_v_heads == kA3b.gdn_v && g.ssm_k_heads == kGdnKeyHeads && g.ssm_state == kGdnHeadDim);
    CHECK(g.conv_channels() == kA3b.conv() && g.value_dim() == kA3b.value());
    CHECK(g.idx_heads == kIdxHeads && g.idx_dim == kA3b.idx_dim && g.idx_top_k == kIdxTopK);
    CHECK(g.n_expert == kExperts && g.n_used == kTopK && g.n_ff == kA3b.ff && g.hc == kHcStreams && g.hc_lr == kA3b.lr);
    for (int l = 0; l < g.n_layers; ++l) CHECK(g.is_qsa(l) == is_full_attention(l));

    const int N = g.n_embd;
    for (int l = 0; l < g.n_layers; ++l) {
        if (g.is_qsa(l)) {
            want_i8(p, file_bytes, blk(l, "attn_q.weight"), N, g.n_head * g.head_dim * 2);
            want_i8(p, file_bytes, blk(l, "attn_k.weight"), N, g.n_head_kv * g.head_dim);
            want_i8(p, file_bytes, blk(l, "attn_v.weight"), N, g.n_head_kv * g.head_dim);
            want_i8(p, file_bytes, blk(l, "attn_output.weight"), g.n_head * g.head_dim, N);
            want_i8(p, file_bytes, blk(l, "indexer.q_proj.weight"), N, g.idx_heads * g.idx_dim);
            want_i8(p, file_bytes, blk(l, "indexer.k_proj.weight"), N, g.idx_dim);
        } else {
            want_i8(p, file_bytes, blk(l, "attn_qkv.weight"), N, g.conv_channels());
            want_i8(p, file_bytes, blk(l, "attn_gate.weight"), N, g.value_dim());
            want_i8(p, file_bytes, blk(l, "ssm_out.weight"), g.value_dim(), N);
        }
        want_i8(p, file_bytes, blk(l, "ffn_gate_shexp.weight"), N, g.n_ff);
        want_i8(p, file_bytes, blk(l, "ffn_up_shexp.weight"), N, g.n_ff);
        want_i8(p, file_bytes, blk(l, "ffn_down_shexp.weight"), g.n_ff, N);
        const ExpertLayer& e = p.experts[(size_t) l];
        const auto bytes = [](int t) -> uint64_t {
            switch (t) {
                case 2: return 144;
                case 16: return 66;
                case 17: return 74;
                case 18: return 98;
                case 21: return 110;
                case 22: return 82;
                case 29: return 56;
                default: return 0;
            }
        };
        CHECK(bytes(e.gu_type) && bytes(e.d_type));
        CHECK(p.int4 == (e.gu_type == 2) && p.int4 == (e.d_type == 2));
        CHECK(e.blob_bytes == (uint64_t) N * g.n_ff / 256 * (2 * bytes(e.gu_type) + bytes(e.d_type)));
        CHECK(e.offset + e.blob_bytes * (uint64_t) g.n_expert <= file_bytes);
        if (l > 0) CHECK(e.offset >= p.experts[(size_t) l - 1].offset + p.experts[(size_t) l - 1].blob_bytes * g.n_expert);
    }
    CHECK(p.head.in == N && p.head.out == g.n_vocab && (p.head.bits == 8 || p.head.bits == 4));
    CHECK(p.head.scales == p.head.codes + (uint64_t) N * g.n_vocab / (p.head.bits == 4 ? 2 : 1));
    CHECK(p.head.scales + p.head.scale_bytes() <= file_bytes);
    CHECK(p.token_embd.bytes == (uint64_t) g.n_vocab * N / 32 * 34);
    CHECK(p.token_embd.offset + p.token_embd.bytes <= file_bytes);
    uint64_t rows = 0;
    for (uint64_t r : g.ple_head_rows) rows += r;
    // the heads' rows, then the table's padding to its row count
    CHECK(p.ple_table.shape.size() == 2 && p.ple_table.shape[1] >= rows);
    if (p.ple_table.shape.size() == 2) CHECK(p.ple_table.bytes == p.ple_table.shape[1] * (uint64_t) g.ple_dim / 32 * (p.ple_table.type == 8 ? 34 : 18));
    CHECK(p.ple_table.offset + p.ple_table.bytes <= file_bytes);
    for (size_t h = 1; h < g.ple_head_offsets.size(); ++h)
        CHECK(g.ple_head_offsets[h] == g.ple_head_offsets[h - 1] + g.ple_head_rows[h - 1]);
    std::printf("qwen4exp pack: %d layers, %zu int8-row matrices, experts %.2f GiB, n-gram table %llu rows\n", g.n_layers,
                p.dense_i8.size(), (double) (p.experts.back().offset + p.experts.back().blob_bytes * g.n_expert - p.experts[0].offset) / (1ull << 30),
                (unsigned long long) rows);
    if (g_fail == 0) std::printf("qwen4exp_pack_test OK\n");
    return g_fail == 0 ? 0 : 1;
}
