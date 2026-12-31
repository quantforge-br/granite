// src/models/qwen4exp/edit_test.cpp - the packed and external residual edit readers: the OpenUncensored safetensors format and
// what it refuses (shape, layers, orthonormal bases, writers, strength range, a pack that already has a section).
#include "models/qwen4exp/edit.hpp"

#include "granite/core/model_format.hpp"
#include "granite/models/qwen4exp/shape.hpp"
#include "granite/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <vector>

using namespace granite::models::qwen4exp;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) std::printf("FAIL: %s\n", what.c_str()), ++failures;
}

constexpr int kWidth = kA3b.embd;

struct Tensor {
    std::string name, dtype = "F32", shape;
    std::vector<float> values;
};

std::string prefix(int layer, const char* weight) {
    return "model.language_model.layers." + std::to_string(layer) + "." + weight;
}
const char* mixer(int layer) { return is_full_attention(layer) ? "self_attn.o_proj.weight" : "linear_attn.out_proj.weight"; }
const char* writers[] = {"", "mlp.experts.down_proj", "mlp.shared_expert.down_proj.weight"};

std::vector<float> basis(bool orthonormal = true) {
    std::vector<float> b((size_t) kWidth * kEditRank, 0.f);
    b[0] = orthonormal ? 1.f : 2.f;   // row 0, column 0
    b[3] = 1.f;                       // row 1, column 1
    return b;
}

// Every writer of the given layers with one basis (row-interleaved [n_embd][2]) and the given scales.
std::vector<Tensor> whole(const std::vector<int>& layers = {8, 9, 10, 11}, float scale = 1.5f) {
    std::vector<Tensor> out;
    for (int layer : layers) {
        for (int w = 0; w < 3; ++w) {
            const std::string name = prefix(layer, w == 0 ? mixer(layer) : writers[w]);
            out.push_back({name + ".B", "F32", "[" + std::to_string(kWidth) + ",2]", basis()});
            out.push_back({name + ".s", "F32", "[1]", {scale}});
        }
    }
    return out;
}

void write(const std::string& path, const std::vector<Tensor>& tensors, size_t cut = 0, bool metadata = true, bool pad = true) {
    std::string header = "{", data;
    bool first = true;
    if (metadata) {
        header += "\"__metadata__\":{\"format\":\"pt\"}";
        first = false;
    }
    for (const Tensor& t : tensors) {
        const size_t lo = data.size(), bytes = t.values.size() * sizeof(float);
        data.append(reinterpret_cast<const char*>(t.values.data()), bytes);
        header += (first ? "\"" : ",\"") + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + t.shape +
                  ",\"data_offsets\":[" + std::to_string(lo) + "," + std::to_string(lo + bytes) + "]}";
        first = false;
    }
    header += "}";
    if (pad) header.resize((header.size() + 7) / 8 * 8, ' ');
    else if (header.size() % 8 == 0) header.insert(1, 1, ' ');
    const uint64_t n = header.size();
    std::string file(reinterpret_cast<const char*>(&n), sizeof n);
    file += header + data;
    if (cut) file.resize(file.size() - cut);
    std::ofstream(path, std::ios::binary) << file;
}

Tensor* find(std::vector<Tensor>& t, const std::string& name) {
    for (Tensor& x : t)
        if (x.name == name) return &x;
    return nullptr;
}

// A sparse .granite with just the metadata and, optionally, its edit section.
bool fixture(Pack& p, const std::string& path, const std::string& meta, const std::vector<float>& data, std::string& err) {
    using namespace granite::core;
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, sizeof h.magic);
    h.version = kModelVersion;
    h.n_sections = data.empty() ? 1 : 2;
    SectionEntry m{}, b{};
    std::strcpy(m.name, "meta");
    m.offset = kSectionAlign;
    m.bytes = meta.size();
    std::strcpy(b.name, "residual_edit");
    b.offset = 2 * kSectionAlign;
    b.bytes = data.size() * sizeof(float);
    h.file_bytes = data.empty() ? m.offset + m.bytes : b.offset + b.bytes;
    std::ofstream f(path, std::ios::binary);
    f.write((const char*) &h, sizeof h).write((const char*) &m, sizeof m);
    if (!data.empty()) f.write((const char*) &b, sizeof b);
    f.seekp(m.offset).write(meta.data(), m.bytes);
    if (!data.empty()) f.seekp(b.offset).write((const char*) data.data(), b.bytes);
    f.close();
    err.clear();
    return f.good() && p.file.open(path, err) && p.file.load_meta(err);
}

void packed(const std::string& path, Pack& pack) {
    const size_t stride = kWidth * kEditRank * sizeof(float);
    const auto layer = [](int l, double scale, int offset) {
        return "{\"layer\":" + std::to_string(l) + ",\"scale\":" + std::to_string(scale) +
               ",\"offset\":" + std::to_string(offset) + "}";
    };
    const auto meta = [](const std::string& layers, int rank = 2, const std::string& name = "residual_edit") {
        return "{\"residual_edit\":{\"section\":\"" + name + "\",\"rank\":" + std::to_string(rank) +
               ",\"layers\":[" + layers + "]}}";
    };
    std::string err;
    const auto read = [&](const std::string& json, const std::vector<float>& data) {
        const bool loaded = fixture(pack, path + ".granite", json, data, err);
        expect(loaded, "read the fixture: " + err);
        if (!loaded) return false;
        err.clear();
        const bool ok = read_packed_edit(pack, err);
        expect(ok == err.empty(), "a packed edit error exactly when refused");
        return ok;
    };
    auto tensors = whole({8, 10});
    for (Tensor& t : tensors) {
        if (t.name.find("layers.10.") == std::string::npos) continue;
        if (t.name.ends_with(".s")) t.values[0] = 0.25f;
        else t.values[0] = -1.f;
    }
    write(path, tensors);
    expect(read_edit(pack, {path, ""}, err), "external edit for comparison");
    const Edit external = pack.edit;
    const auto one = basis();
    auto two = one;
    two.insert(two.end(), one.begin(), one.end());
    auto three = two;
    three.insert(three.end(), one.begin(), one.end());
    three[two.size()] = -1.f;
    const std::string first = layer(8, 1.5, 0), zero = layer(8, 0, 0);
    const std::string ambiguous = R"({"layer":9,"scale":1,"sc\u0061le":0,"offset":)" + std::to_string(stride) + "}";
    expect(!fixture(pack, path + ".granite", meta(first + "," + ambiguous + "," + layer(10, 0.25, 2 * stride)), three, err)
               && err.find("duplicate object key") != std::string::npos,
           "a duplicate scale cannot silently disable a packed layer");
    const auto placed = [&](const Edit& e) {
        return e.layers.size() == 2 && e.layers[0].layer == 8 && e.layers[0].scale == 1.5f && e.layers[0].basis == 0 &&
               e.layers[1].layer == 10 && e.layers[1].scale == 0.25f && e.layers[1].basis == stride;
    };
    const auto conflict = [&](const EditOptions& options) {
        err.clear();
        return !read_edit(pack, options, err) && err.find("residual_edit section") != std::string::npos;
    };
    const Edit& edit = pack.edit;
    expect(read(meta(first + "," + layer(9, 0, stride) + "," + layer(10, 0.25, 2 * stride)), three) &&
               read_edit(pack, {}, err) && placed(edit) && placed(external) && edit.bytes == external.bytes,
           "both sources give the same active layers and bytes after an interior zero");
    expect(conflict({path, ""}) && conflict({path, "1.0"}) && conflict({"", "1.0"}), "a section precludes external options");
    expect(read(meta(zero), one) && edit.layers.empty() && edit.bytes.empty() && conflict({path, ""}) && conflict({"", "1.0"}),
           "zero still owns the section but leaves no upload or edit identity");
    expect(!read("{}", one) && !read(meta(first), {}), "section and metadata must occur together");
    expect(!read(meta(""), one) && !read(meta(first, 3), one) && !read(meta(first, 2, "other"), one), "section description");
    expect(!read(meta(first), two) && !read(meta(first + "," + layer(9, 1, stride)), one), "exact length");
    expect(!read(meta(layer(0, 0, 0)), one) && !read(meta(layer(kLayers, 0, 0)), one), "unavailable layers even at zero");
    expect(!read(meta(zero + "," + layer(8, 1, stride)), two) && !read(meta(zero + "," + layer(7, 1, stride)), two),
           "unique ascending layers including zero gains");
    for (int offset : {-1, 0, 8, (int) stride + 16})
        expect(!read(meta(first + "," + layer(9, 1, offset)), two), "contiguous offsets in layer order");
    expect(!read(meta(layer(8, -1, 0)), one) && !read(meta(layer(8, 2.1, 0)), one), "packed gain range");
    expect(!read(meta(R"({"layer":8,"scale":1e999,"offset":0})"), one), "a non-finite packed scale");
    expect(!read(meta(zero), basis(false)), "non-unit basis even at zero");
    two.back() = std::numeric_limits<float>::quiet_NaN();
    expect(!read(meta(first + "," + layer(9, 0, stride)), two) && edit.layers.empty() && edit.bytes.empty(),
           "a non-finite last basis rejects the entire edit");
    expect(read(meta(layer(8, 2, 0)), one) && read("{}", {}) && edit.layers.empty() && edit.bytes.empty(),
           "a plain pack clears the previous edit");
}

}  // namespace

int main() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("qwen4exp_edit_test_" + std::to_string(granite::platform::process_id()));
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "edit.safetensors").string();

    Pack pack;
    pack.geo.n_embd = kWidth;
    pack.geo.n_layers = kLayers;
    pack.geo.ple_layer = 1;
    Edit& edit = pack.edit;
    std::string err;
    const auto read = [&](const EditOptions& o) {
        err.clear();
        const bool ok = read_edit(pack, o, err);
        expect(ok == err.empty(), "an error text exactly when refused");
        return ok;
    };

    // the real file's shape: layers 8..33, all with the same basis and scale
    std::vector<int> many;
    for (int l = 8; l <= 33; ++l) many.push_back(l);
    write(path, whole(many));
    expect(read({path, ""}) && edit.layers.size() == many.size() && edit.bytes.size() == many.size() * kWidth * kEditRank * 4,
           "a whole file");
    bool placed = edit.layers.size() == many.size();
    for (size_t i = 0; placed && i < edit.layers.size(); ++i) {
        const ResidualEdit& e = edit.layers[i];
        placed = e.layer == many[i] && e.scale == 1.5f && e.basis == i * kWidth * kEditRank * 4 && e.basis % 16 == 0;
    }
    expect(placed, "every layer in order, its scale and its 16-byte aligned basis");
    expect(read({path, ""}) && !edit.bytes.empty() &&
               std::memcmp(edit.bytes.data(), basis().data(), edit.bytes.size() < basis().size() * sizeof(float) ? edit.bytes.size() : basis().size() * sizeof(float)) == 0,
           "the bases copied in layer order");
    expect(read({path, "0.75"}) && edit.layers.size() == many.size() && edit.layers[0].scale == 0.75f && edit.layers.back().scale == 0.75f,
           "a strength replaces every scale");
    expect(read({path, "0"}) && edit.bytes.empty() && edit.layers.empty(), "a strength of 0 is no edit");
    expect(read({path, "2"}) && edit.layers[0].scale == 2.f, "a strength at the top of the range");
    for (const char* bad : {"x", "0.5x", "-0.5", "2.5", "nan", "inf"})
        expect(!read({path, bad}), std::string("a strength of ") + bad);
    expect(read({"", ""}) && edit.bytes.empty(), "no file and no strength is no edit");
    expect(!read({"", "1.0"}), "--edit-strength without --edit");
    const auto refused = [&](const char* what, const std::function<void(std::vector<Tensor>&)>& change,
                             const std::string& strength = "") {
        std::vector<Tensor> t = whole();
        change(t);
        write(path, t);
        expect(!read({path, strength}), what);
    };
    refused("a missing tensor even with a zero override", [](auto& t) { t.pop_back(); }, "0");
    refused("a zero scale past the model", [](auto& t) { t = whole({kLayers}, 0.f); });
    refused("a zero scale at the folded layer", [](auto& t) { t = whole({0}, 0.f); });
    refused("a negative scale", [](auto& t) { t = whole({8}, -0.5f); });
    refused("an excessive scale even with an override", [](auto& t) { t = whole({8}, 2.01f); }, "1");
    refused("a repeated dtype", [](auto& t) { t[0].dtype = R"(F16","dtype":"F32)"; });
    write(path, whole({8}), 0, true, false);
    expect(read({path, ""}) && edit.layers.size() == 1 && edit.layers[0].scale == 1.5f, "unpadded header");
    write(path, whole({8}, 0.f));
    expect(read({path, ""}) && edit.bytes.empty() && edit.layers.empty(), "no upload for file zeros");
    expect(read({path, "1"}) && edit.layers.size() == 1 && edit.layers[0].scale == 1.f, "override a file zero");
    refused("an invalid basis even at zero strength", [](auto& t) {
        t = whole({8}, 0.f);
        for (auto& x : t) if (x.name.ends_with(".B")) x.values = basis(false);
    }, "0");
    write(path, whole({8}, 2.f));
    expect(read({path, ""}) && edit.layers.size() == 1 && edit.layers[0].scale == 2.f, "largest valid file scale");
    refused("a tensor that is missing", [](auto& t) { t.pop_back(); });
    refused("a layer with only its mixer edited", [](auto& t) {
        t.erase(t.begin());   // layer 8's mixer.B
        t.erase(t.begin());   // layer 8's mixer.s
    });
    refused("a layer with one writer's scale different", [](auto& t) {
        find(t, prefix(9, "mlp.experts.down_proj") + ".s")->values[0] = 1.0f;
    });
    refused("a layer whose writer's basis is not orthonormal", [](auto& t) {
        std::vector<float>& v = find(t, prefix(10, "mlp.experts.down_proj") + ".B")->values;
        v[3] = 0.f;   // row 1, column 1 removed
    });
    refused("a layer with its writers' bases differing without breaking orthonormality", [](auto& t) {
        std::vector<float>& v = find(t, prefix(10, "mlp.experts.down_proj") + ".B")->values;
        v[0] = 0.f;
        v[1] = 1.f;
        v[2] = 1.f;
        v[3] = 0.f;
    });
    refused("an edit of a weight that does not write a block output", [](auto& t) {
        std::vector<float> b = basis();
        const std::string name = prefix(10, "self_attn.q_proj.weight");
        t.push_back({name + ".B", "F32", "[" + std::to_string(kWidth) + ",2]", b});
        t.push_back({name + ".s", "F32", "[1]", {1.5f}});
    });
    refused("a layer whose mixer does not match its kind", [](auto& t) {
        for (Tensor& x : t)
            for (int w = 0; w < 3; ++w)
                if (x.name.rfind(prefix(8, mixer(8)), 0) == 0)
                    x.name.replace(0, std::strlen("model.language_model.layers.8.linear_attn.out_proj.weight"),
                                   prefix(8, "self_attn.o_proj.weight"));
    });
    refused("a tensor of another type", [](auto& t) { t[0].dtype = "BF16"; });
    refused("a basis of another rank", [](auto& t) {
        for (int w = 0; w < 3; ++w) {
            Tensor* b = find(t, prefix(8, w == 0 ? mixer(8) : writers[w]) + ".B");
            b->shape = "[" + std::to_string(kWidth) + ",3]";
        }
    });
    refused("a basis of another width", [](auto& t) {
        find(t, prefix(8, mixer(8)) + ".B")->shape = "[" + std::to_string(kWidth - 1) + ",2]";
    });
    refused("a scale of another shape", [](auto& t) { find(t, prefix(8, mixer(8)) + ".s")->shape = "[2]"; });
    refused("a basis shorter than its shape", [](auto& t) { find(t, prefix(8, mixer(8)) + ".B")->values.pop_back(); });
    refused("a value that is not finite", [](auto& t) {
        find(t, prefix(8, mixer(8)) + ".B")->values[3] = std::numeric_limits<float>::quiet_NaN();
    });
    refused("a scale that is not finite", [](auto& t) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for (int w = 0; w < 3; ++w) find(t, prefix(8, w == 0 ? mixer(8) : writers[w]) + ".s")->values[0] = nan;
    });
    refused("a basis that is not orthonormal", [](auto& t) {
        for (int w = 0; w < 3; ++w) find(t, prefix(8, w == 0 ? mixer(8) : writers[w]) + ".B")->values = basis(false);
    });
    refused("a basis of zeros", [](auto& t) {
        for (int w = 0; w < 3; ++w)
            std::fill(find(t, prefix(8, w == 0 ? mixer(8) : writers[w]) + ".B")->values.begin(),
                      find(t, prefix(8, w == 0 ? mixer(8) : writers[w]) + ".B")->values.end(), 0.f);
    });
    refused("the layer the n-gram embedding folds", [](auto& t) {
        std::vector<Tensor> add;
        for (int w = 0; w < 3; ++w) {
            const std::string name = prefix(0, w == 0 ? mixer(0) : writers[w]);
            add.push_back({name + ".B", "F32", "[" + std::to_string(kWidth) + ",2]", basis()});
            add.push_back({name + ".s", "F32", "[1]", {1.5f}});
        }
        t.insert(t.end(), add.begin(), add.end());
    });
    refused("a layer past the model", [](auto& t) {
        std::vector<Tensor> add;
        for (int w = 0; w < 3; ++w) {
            const std::string name = prefix(kLayers, w == 0 ? mixer(kLayers) : writers[w]);
            add.push_back({name + ".B", "F32", "[" + std::to_string(kWidth) + ",2]", basis()});
            add.push_back({name + ".s", "F32", "[1]", {1.5f}});
        }
        t.insert(t.end(), add.begin(), add.end());
    });
    refused("a key that is not a layer's tensor", [](auto& t) { t.push_back({"other.weight", "F32", "[1]", {0.f}}); });
    refused("no tensors at all", [](auto& t) { t.clear(); });
    std::vector<Tensor> t = whole();
    write(path, t, 4);
    expect(!read({path, ""}), "a file cut short");
    write(path, t, 0, false);
    expect(read({path, ""}), "no __metadata__ is still an edit");
    std::ofstream(path, std::ios::binary) << "short";
    expect(!read({path, ""}), "a file with no header");
    packed(path, pack);
    std::filesystem::remove_all(dir);
    expect(!read({path, ""}), "a file that is not there");

    if (!failures) std::printf("ok\n");
    return failures ? 1 : 0;
}
