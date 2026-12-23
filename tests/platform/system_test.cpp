// tests/platform/system_test.cpp - the host-system questions in granite/platform/system.hpp, the DynLib loader and the
// memory-accounting paths. CPU only. Each answer is checked for being usable; none depends on a particular machine.
#include "granite/platform/dynlib.hpp"
#include "granite/platform/file.hpp"
#include "granite/platform/memory.hpp"
#include "granite/platform/system.hpp"

#include <cstdio>
#include <fstream>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("system %-60s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}
}  // namespace

int main() {
    using namespace granite::platform;
    check(process_id() > 0, "process_id is positive");

    // the root is two path components above the executable: what is left of the path is "/<dir>/<name>"
    const std::string self = module_path(), root = install_root();
    const std::string rest = self.compare(0, root.size(), root) == 0 ? self.substr(root.size()) : std::string();
    int seps = 0;
    for (char c : rest) seps += c == '/';
    check(!root.empty() && seps == 2 && rest[0] == '/', "install_root is the directory above the executable's own");
    (void) stderr_is_terminal();   // either answer is valid; the call must not fail

    const std::string mi = meminfo_path();
    check((bool) std::ifstream(mi), "the memory accounting file named is readable");
    check(!self_cgroup_path().empty() && !cgroup_root().empty(), "and the cgroup paths come with it");
    check(available_memory() > 0, "available_memory reads");

    const ProcessMemory pm = process_memory();
    check(pm.rss_mib > 0 && pm.avail_mib > 0, "process_memory reads this process's resident set");

    std::string dev;
    const int rot = disk_rotational(temp_dir(), dev);
    check(rot >= -1 && rot <= 1, "disk_rotational answers 1, 0 or unknown");
    const ThreadWaits w = threads_in_disk_wait();
    check(w.waiting <= w.threads, "threads_in_disk_wait counts waiting within all");
    check(w.threads >= 1, "and lists this process's threads");

    check(gpu_memory_pages() == (host_os_name() == "WSL2"), "gpu_memory_pages: only WSL2's driver pages");
    const DynLib nvml = DynLib::open_nvml();
    if (nvml) {
        check(nvml.sym<void*>("nvmlInit_v2") != nullptr, "the management library, when present, exports nvmlInit_v2");
        check(nvml.sym<void*>("granite_no_such_symbol") == nullptr, "and a missing symbol is null");
    } else {
        std::printf("system: no GPU management library here; the loader returned empty\n");
    }
    DynLib moved = DynLib();
    check(!moved, "an empty DynLib is false");

    // application libraries: a name nobody ships loads nothing; the C runtime's own does load, and names its file
    check(!DynLib::open_app(DynLib::versioned_name("granite_no_such_library", 99)), "open_app: a missing library is empty");
    check(DynLib::versioned_name("avformat", 62) == "libavformat.so.62", "versioned_name spells the soname");
    const DynLib crt = DynLib::open_app("libc.so.6");
    check((bool) crt && !crt.path().empty(), "open_app: the C runtime loads and path() names its file");
    return failures ? 1 : 0;
}
