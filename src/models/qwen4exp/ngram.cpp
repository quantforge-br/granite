// src/models/qwen4exp/ngram.cpp - the PLE n-gram hash and the embedding table read.  See ngram.hpp.
#include "models/qwen4exp/ngram.hpp"

#include "granite/artifact/gguf_reader.hpp"
#include "granite/core/loader.hpp"
#include "granite/core/ram_load.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/log.hpp"
#include "granite/platform/memory.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <string>

namespace granite::models::qwen4exp {

std::string ple_consts_from_meta(const GgufFile& g, PleConsts& out) {
    auto array = [&](const char* key, int want, uint64_t* into) -> std::string {
        const MetaValue* v = g.get(key);
        if (!v || v->type != MetaType::ARRAY) return std::string("missing ") + key;
        if (v->count != (uint64_t) want || v->items.size() != (size_t) want)
            return std::string(key) + " has " + std::to_string(v->count) + " values, the engine hashes " +
                   std::to_string(want);
        for (int i = 0; i < want; ++i) into[i] = v->items[(size_t) i].u;
        return {};
    };
    PleConsts c{};
    for (const std::string& e : {array("qwen4exp.ple.layer_multipliers", NGRAM_SIZE, c.mult),
                                 array("qwen4exp.ple.head_vocab_sizes", PLE_N_HEADS, c.vocab),
                                 array("qwen4exp.ple.head_offsets", PLE_N_HEADS, c.offset)})
        if (!e.empty()) return e;
    if (const MetaValue* v = g.get("qwen4exp.ple.eos_token_id")) c.eos = (int32_t) v->u;
    out = c;
    return {};
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // the first term is assigned and the rest XORed into it; every product wraps mod 2^64
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is oldest first: the predecessor s positions back is entry (n_prev - s)
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // the cut is taken before the value is stored: the position whose predecessor is EOS is itself EOS
            cut = cut || t < 0 || t == c.eos;
            ctx[s] = cut ? c.eos : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
constexpr uint32_t kTypeIq4Nl = 20, kTypeQ8 = 8;
const char* const kTableName = "per_layer_token_embd.weight";
}  // namespace

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row(const uint8_t* row, float* out) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = kernels::f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
    }
}

struct PleTable::Impl {
    std::unique_ptr<GgufFile> file;   ///< Mmap: the mapping the rows are read through
    core::RamAllocation ram;          ///< Ram: the table
    core::RamPin pin;
    bool pin_ran = false;
    const uint8_t* data = nullptr;
    const uint8_t* device = nullptr;
    uint64_t n_rows = 0;
    int row_bytes = PLE_ROW_BYTES;
    PleIo mode = PleIo::Ram;

    void decode(uint32_t row, float* out) const {
        if (data == nullptr || row >= n_rows) std::memset(out, 0, (size_t) PLE_HEAD_DIM * sizeof(float));
        else if (row_bytes == PLE_ROW_BYTES) iq4nl_dequant_row(data + (size_t) row * row_bytes, out);
        else {
            const uint8_t* p = data + (size_t) row * row_bytes;
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b, p += 34) {
                uint16_t bits;
                std::memcpy(&bits, p, 2);
                const float d = kernels::f32_from_f16(bits);
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (int8_t) p[2 + j];
            }
        }
    }
    // after the read: registered with the driver with a mapped alias, else locked in the working set
    bool pin_table() {
        pin = core::pin_ram(ram, {}, /*mapped=*/true, &device);
        pin_ran = true;
        const double gib = (double) ram.bytes() / (1u << 30);
        if (device == nullptr)
            granite::log::warn("granite qwen4exp", "%.2f GiB of n-gram rows could not be pinned (%s)", gib, pin.refused.c_str());
        else
            granite::log::info("granite qwen4exp", "%.2f GiB of n-gram rows are pinned in RAM", gib);
        return true;
    }
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); }

bool PleTable::open(const std::string& path, std::string& err, const PleIoOptions& io) {
    close();
    Impl& m = *impl_;
    try {
        m.file = std::make_unique<GgufFile>(path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = m.file->find(kTableName);
    if (t == nullptr) {
        err = std::string(kTableName) + " is not in " + path;
        close();
        return false;
    }
    // [PLE_HEAD_DIM, rows]: ne0 is the fast axis, so a row is PLE_HEAD_DIM contiguous values
    if ((t->type != kTypeIq4Nl && t->type != kTypeQ8) || t->shape.size() != 2 || t->shape[0] != (uint64_t) PLE_HEAD_DIM || t->shape[1] == 0 ||
        t->shape[1] > (uint64_t) UINT32_MAX + 1) {
        err = std::string(kTableName) + " is " + t->type_name() + " " + std::to_string(t->shape.size()) +
              "-d, not IQ4_NL or Q8_0 rows of " + std::to_string(PLE_HEAD_DIM) + " values";
        close();
        return false;
    }
    m.row_bytes = t->type == kTypeQ8 ? PLE_Q8_ROW_BYTES : PLE_ROW_BYTES;
    const uint64_t n_rows = t->shape[1], bytes = n_rows * (uint64_t) m.row_bytes;
    const uint64_t have = m.file->file_size() - m.file->data_start();
    if (t->offset > have || bytes > have - t->offset) {
        err = std::string(kTableName) + ": " + std::to_string(n_rows) + " rows of " + std::to_string(m.row_bytes) +
              " B at offset " + std::to_string(t->offset) + " lie outside " + path;
        close();
        return false;
    }
    if (io.first_row >= n_rows) {
        err = "n-gram table: the requested suffix starts beyond the last row";
        close();
        return false;
    }
    const uint64_t skip = io.first_row * m.row_bytes;
    const uint64_t remaining = bytes - skip;
    m.n_rows = n_rows - io.first_row;
    m.mode = io.mode;
    if (io.mode == PleIo::Mmap) {
        m.data = static_cast<const uint8_t*>(m.file->tensor_data(*t)) + skip;
        return true;
    }
    // Ram: the parse gave the table's file offset; its mapping is not kept
    const uint64_t file_off = m.file->data_start() + t->offset + skip;
    m.file.reset();
    if (!m.ram.allocate(remaining, /*pin=*/true)) {
        err = "cannot allocate " + std::to_string(remaining >> 20) + " MiB of RAM for the n-gram table";
        close();
        return false;
    }
    m.data = m.ram.data();
    core::LoadPlan own;
    core::LoadPlan& plan = io.plan != nullptr ? *io.plan : own;
    core::LoadItem item;
    item.file = plan.file(path);
    item.off = file_off;
    item.bytes = remaining;
    item.host = m.ram.data();
    plan.add(item);
    plan.after_reads([&m](std::string&) { return m.pin_table(); });
    if (io.plan != nullptr) return true;   // the caller's run reads and pins it
    core::Loader loader;
    if (!loader.run(own, err)) {
        close();
        return false;
    }
    return true;
}

void PleTable::close() {
    Impl& m = *impl_;
    if (m.pin_ran) core::unpin_ram(m.ram.data(), m.pin);
    m.pin = {};
    m.pin_ran = false;
    m.ram.reset();
    m.file.reset();
    m.data = nullptr;
    m.device = nullptr;
    m.n_rows = 0;
    m.mode = PleIo::Ram;
}

bool PleTable::is_open() const { return impl_->data != nullptr; }
uint64_t PleTable::rows() const { return impl_->n_rows; }

void PleTable::read_row(uint32_t row, float* out) const { impl_->decode(row, out); }

bool PleTable::gather_rows(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) const {
    const Impl& m = *impl_;
    if (m.data == nullptr) {
        err = "PleTable::gather_rows: the table is not open";
        return false;
    }
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    constexpr size_t kStep = 16 * PLE_N_HEADS;   // a mapped table is asked for a step's rows at once, then read
    for (size_t i0 = 0; i0 < n; i0 += kStep) {
        const size_t k = std::min(kStep, n - i0);
        prefetch_rows(rows + i0, k / PLE_N_HEADS);
        for (size_t j = 0; j < k; ++j) m.decode(rows[i0 + j], out + (i0 + j) * PLE_HEAD_DIM);
    }
    return true;
}

void PleTable::prefetch_rows(const uint32_t* rows, size_t n_tokens) const {
    const Impl& m = *impl_;
    if (m.mode != PleIo::Mmap || m.data == nullptr) return;
    constexpr size_t kBatch = 256;
    const void* addrs[kBatch];
    uint64_t sizes[kBatch];
    size_t a = 0;
    for (size_t i = 0; i < n_tokens * (size_t) PLE_N_HEADS; ++i) {
        if (rows[i] >= m.n_rows) continue;
        addrs[a] = m.data + (size_t) rows[i] * m.row_bytes;
        sizes[a] = m.row_bytes;
        if (++a == kBatch) {
            platform::advise_willneed(addrs, sizes, a);
            a = 0;
        }
    }
    if (a > 0) platform::advise_willneed(addrs, sizes, a);
}

bool PleTable::host_view(PleHostView& v) const {
    const Impl& m = *impl_;
    if (m.mode != PleIo::Ram || m.data == nullptr) return false;
    v.data = m.data;
    v.device = m.device;
    v.n_rows = m.n_rows;
    v.row_bytes = m.row_bytes;
    return true;
}

}  // namespace granite::models::qwen4exp
