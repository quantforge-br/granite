#pragma once
// The .granite model file: one file holds everything the engine, the server and the vision sidecar load.
//
// Layout (little-endian):
//   [0, 64 KiB)          FileHeader, then n_sections SectionEntry records (the table fits in the first 64 KiB)
//   every section        starts at a multiple of kSectionAlign, so it can be mapped, read with O_DIRECT and
//                        backed by huge pages; the bytes between sections are zero
//
// A section's bytes are opaque to the container; what each one holds is listed below.  Text sections are UTF-8.
// tools/model_file.py is the Python side of this layout and must stay byte-compatible with it.
//
// Sections (version 2; docs/granite-file-changelog.md lists what each version holds):
//   meta                     JSON: format/version, model name, the source GGUF metadata the engine and the server read
//                            (`gguf_kv`, with the sampling defaults as general.sampling.*), the type, shape, size and
//                            offset in `gguf` of every source tensor (`tensors`), provenance (source files, sizes,
//                            sha256) and the license / attribution text
//   tokenizer/<file>         the tokenizer directory's files (tokenizer.json, vocab.json, merges.txt,
//                            token_type.json, chat_template.jinja)
//   dense                    the dense weight pool
//   dense.index              its tensor index (text, first line "# dense index v3")
//   experts                  the routed experts' blobs
//   experts.layout           their per-layer layout (text, first line "# experts v3"; offsets relative to `experts`)
//   gguf                     every non-expert tensor of the source GGUFs (token_embd.weight,
//                            per_layer_token_embd.weight, ...), raw bytes, each starting at a multiple of
//                            kTensorAlign within the section; meta.tensors[name].offset is relative to the section
//   mtp/dense, mtp/dense.index, mtp/experts, mtp/draft_vocab
//                            the drafter (the files of an mtp runtime directory)
//   hc8                      the 8-bit copies of the hyper-connection matrices (model_file.hpp), when the pack has
//                            no hc_fp8
//   hc_fp8                   the hyper-connection matrices as E4M3 rows with a BF16 scale each; meta.hc_fp8 maps them
//   dense_i8                 int8 [out][in] projections with an FP32 scale per row; meta.dense_i8 maps them
//   head_i8                  the output head as int8 rows with an FP32 scale per row; meta.head_i8 maps it
//   head_i4                  the output head as int4 codes with an FP16 scale a group of 32, its rows in blocks of 32, in
//                            place of head_i8; meta.head_i4 maps it
//   dflash2                  a block drafter's safetensors, whole; meta.dflash2 maps it
//   residual_edit            a residual edit: its projector bases, F32, which meta.residual_edit maps, or the whole edit
//                            file a pack carries in place of --edit; the model's adapter says which
//   vision/mmproj            the vision projector GGUF, whole
//   vision/<name>            anything else the vision sidecar reads
#include <cstdint>

namespace granite::core {

constexpr char kModelMagic[8] = {'G', 'R', 'A', 'N', 'I', 'T', 'M', 'F'};
constexpr uint32_t kModelVersion = 2;
constexpr uint64_t kSectionAlign = 2ull << 20;
constexpr uint64_t kHeaderBytes = 64ull << 10;
constexpr uint64_t kTensorAlign = 4096;

struct FileHeader {
    char magic[8];           ///< kModelMagic
    uint32_t version;        ///< kModelVersion
    uint32_t n_sections;
    uint64_t file_bytes;     ///< the whole file, for a truncation check
    uint8_t reserved[40];
};
static_assert(sizeof(FileHeader) == 64);

struct SectionEntry {
    char name[64];           ///< NUL-padded
    uint64_t offset;         ///< from the start of the file, a multiple of kSectionAlign
    uint64_t bytes;
    uint8_t sha256[32];
    uint8_t reserved[16];
};
static_assert(sizeof(SectionEntry) == 128);

constexpr uint32_t kMaxSections = (uint32_t) ((kHeaderBytes - sizeof(FileHeader)) / sizeof(SectionEntry));

}  // namespace granite::core
