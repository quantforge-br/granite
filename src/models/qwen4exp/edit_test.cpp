// src/models/qwen4exp/edit_test.cpp - the runtime residual edit's reader: the OpenUncensored safetensors format and
// what it refuses (shape, layers, orthonormal bases, writers, strength range, a pack that already has a section).
#include "models/qwen4exp/edit.hpp"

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
    Edit edit;
    std::string err;
    const auto read = [&](const EditOptions& o) {
        err.clear();
        const bool ok = read_edit(pack, o, edit, err);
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
    pack.edits.push_back({8, 1.5f, 0});
    expect(!read({path, ""}), "--edit on a pack with a residual_edit section");
    expect(!read({path, "1.0"}), "--edit with a strength on a pack with a residual_edit section");
    expect(!read({"", "1.0"}), "--edit-strength alone on a pack with a residual_edit section");
    expect(read({"", ""}), "no flags on a pack with a residual_edit section");
    pack.edits.clear();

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
    std::filesystem::remove_all(dir);
    expect(!read({path, ""}), "a file that is not there");

    // the entry checks a pack's section shares: order, range, alignment, the folded layer
    std::vector<ResidualEdit> out;
    std::vector<EditEntry> entries;
    std::string cerr;
    const uint64_t one = (uint64_t) kWidth * kEditRank * 4;
    expect(check_edit_entries({{8, 1.5f, 0}, {9, 1.5f, one}}, kEditRank, pack.geo, 100, 2 * one, out, cerr, "x") && out.size() == 2 &&
               out[0].basis == 100 && out[1].basis == 100 + one,
           "entries checked in order with their base");
    out.clear();
    expect(!check_edit_entries({{9, 1.5f, 0}, {8, 1.5f, one}}, kEditRank, pack.geo, 0, 2 * one, out, cerr, "x"), "entries out of order");
    out.clear();
    expect(!check_edit_entries({{8, 1.5f, 8}}, kEditRank, pack.geo, 0, one + 8, out, cerr, "x"), "a basis not 16-byte aligned");
    out.clear();
    expect(!check_edit_entries({{8, 1.5f, one}}, kEditRank, pack.geo, 0, one, out, cerr, "x"), "a basis past the bytes");
    out.clear();
    expect(!check_edit_entries({{0, 1.5f, 0}}, kEditRank, pack.geo, 0, one, out, cerr, "x"), "the folded layer");
    out.clear();
    expect(!check_edit_entries({{8, std::numeric_limits<float>::infinity(), 0}}, kEditRank, pack.geo, 0, one, out, cerr, "x"), "a scale that is not finite");
    out.clear();
    expect(!check_edit_entries({{8, 1.5f, 0}}, kEditRank + 1, pack.geo, 0, one, out, cerr, "x"), "another rank");
    if (!failures) std::printf("ok\n");
    return failures ? 1 : 0;
}
