#include "models/muse_glimmer/edit.hpp"

#include <cstdio>
#include <string>

using namespace granite::models::muse_glimmer;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s PACK EDIT\n", argv[0]);
        return 2;
    }
    Pack pack;
    std::string err;
    if (!open_pack(argv[1], pack, err)) {
        std::fprintf(stderr, "pack: %s\n", err.c_str());
        return 1;
    }
    Edit edit;
    if (!read_edit(pack, EditOptions{argv[2], "1.0"}, edit, err)) {
        std::fprintf(stderr, "edit: %s\n", err.c_str());
        return 1;
    }
    if (edit.data.size() != (size_t) kEditLayers * kEditStride) return 1;
    std::printf("edit ok: %zu floats\n", edit.data.size());
    return 0;
}
