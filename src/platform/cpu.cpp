// src/platform/cpu.cpp - see include/granite/platform/cpu.hpp.
#include "granite/platform/cpu.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <utility>

#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include "affinity_linux.hpp"

namespace granite::platform {

namespace {
// A kernel CPU list file ("0-7", "0-3,8-11", "5"): mark[cpu] = 1 for each CPU it names. False when the file is
// missing, empty or not a list.
bool read_cpu_list(const char* path, std::vector<char>& mark) {
    mark.clear();
    std::FILE* f = std::fopen(path, "r");
    if (!f) return false;
    char buf[1024];
    const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
    std::fclose(f);
    buf[n] = 0;
    const char* s = buf;
    bool any = false;
    while (*s) {
        char* end = nullptr;
        const long lo = std::strtol(s, &end, 10);
        if (end == s || lo < 0) return false;
        long hi = lo;
        s = end;
        if (*s == '-') {
            hi = std::strtol(s + 1, &end, 10);
            if (end == s + 1 || hi < lo) return false;
            s = end;
        }
        if (hi >= 1 << 20) return false;
        if ((size_t) hi >= mark.size()) mark.resize((size_t) hi + 1, 0);
        for (long c = lo; c <= hi; ++c) mark[(size_t) c] = 1;
        any = true;
        if (*s == ',') ++s;
        else if (*s == '\n' || *s == 0) break;
        else return false;
    }
    return any;
}
}  // namespace

CpuTopology detect_cpu_topology(bool skip_first, CpuAffinity affinity) {
    CpuTopology topo;
    // The logical CPUs this process may run on, ONE PER PHYSICAL CORE: SMT siblings share a core's load/store
    // bandwidth, so a worker on each would put two workers on one core.  sysfs names each CPU's (package, core); the
    // first allowed CPU of each pair is kept, so a taskset that leaves out the first sibling still gets its core.
    // Without sysfs every allowed CPU counts.
    auto topo_read = [](int cpu, const char* what) -> long {
        char path[96];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, what);
        long v = -1;
        if (std::FILE* f = std::fopen(path, "r")) {
            if (std::fscanf(f, "%ld", &v) != 1) v = -1;
            std::fclose(f);
        }
        return v;
    };
    auto cap_read = [](int cpu) -> long {
        char path[96];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
        long v = -1;
        if (std::FILE* f = std::fopen(path, "r")) {
            if (std::fscanf(f, "%ld", &v) != 1) v = -1;
            std::fclose(f);
        }
        return v;
    };

    std::vector<int> allowed;
    std::vector<unsigned long> allowed_mask;
    if (detail::get_thread_affinity(allowed_mask, &allowed) != 0) {
        for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) allowed.push_back((int) i);
    }

    struct CoreLinux {
        int cpu = -1;
        long pkg = -1;
        long core = -1;
        long cap = -1;
        bool is_sibling = false;
    };
    std::vector<CoreLinux> all_cpus;
    std::vector<std::pair<long, long>> seen_phys;
    long max_cap = 0, min_cap = 1000000;

    for (int cpu : allowed) {
        CoreLinux cl;
        cl.cpu = cpu;
        cl.pkg = topo_read(cpu, "physical_package_id");
        cl.core = topo_read(cpu, "core_id");
        cl.cap = cap_read(cpu);
        if (cl.cap > 0) {
            max_cap = std::max(max_cap, cl.cap);
            min_cap = std::min(min_cap, cl.cap);
        }
        if (cl.pkg >= 0 && cl.core >= 0) {
            const std::pair<long, long> key{cl.pkg, cl.core};
            if (std::find(seen_phys.begin(), seen_phys.end(), key) != seen_phys.end()) {
                cl.is_sibling = true;
            } else {
                seen_phys.push_back(key);
            }
        }
        all_cpus.push_back(cl);
    }

    // x86 kernels publish no cpu_capacity (the file comes from the arch_topology driver, which x86 does not build), so
    // a hybrid Intel processor read as one class of cores. Its classes are the CPU lists of the kernel's two hybrid
    // PMUs instead (Linux 5.13 and later): cpu_core names the performance cores' CPUs, cpu_atom the efficient ones.
    // They stand in as two capacities for the rule below. A CPU in neither list keeps none and counts as efficient.
    if (max_cap == 0) {
        std::vector<char> in_core, in_atom;
        if (read_cpu_list("/sys/devices/cpu_core/cpus", in_core) && read_cpu_list("/sys/devices/cpu_atom/cpus", in_atom)) {
            const auto has = [](const std::vector<char>& mark, int cpu) {
                return cpu >= 0 && (size_t) cpu < mark.size() && mark[(size_t) cpu] != 0;
            };
            for (auto& cl : all_cpus) {
                if (has(in_core, cl.cpu)) cl.cap = 1024;
                else if (has(in_atom, cl.cpu)) cl.cap = 512;
                if (cl.cap > 0) {
                    max_cap = std::max(max_cap, cl.cap);
                    min_cap = std::min(min_cap, cl.cap);
                }
            }
        }
    }

    // A core class is a capacity band, not one value: cores of one class report different capacities.
    // Cores above the midpoint of the extremes are the fast class; a gap under 10% is one class.
    const long mid_cap = (max_cap + min_cap) / 2;
    const bool cap_gap = max_cap > 0 && (long long) max_cap * 10 > (long long) min_cap * 11;
    topo.is_hybrid = cap_gap;
    if (topo.is_hybrid) {
        for (const auto& cl : all_cpus) {
            if (cl.cap > mid_cap) {
                if (!cl.is_sibling) topo.p_cores++;
                topo.p_threads++;
            } else {
                if (!cl.is_sibling) topo.e_cores++;
            }
        }
    } else {
        topo.p_cores = (int) seen_phys.size();
        topo.p_threads = (int) all_cpus.size();
    }

    if (affinity == CpuAffinity::All || !topo.is_hybrid) {
        if (topo.is_hybrid)
            std::stable_sort(all_cpus.begin(), all_cpus.end(),
                             [](const CoreLinux& x, const CoreLinux& y) { return x.cap > y.cap; });
        for (const auto& cl : all_cpus) {
            if (!cl.is_sibling) topo.worker_cores.push_back(cl.cpu);
        }
        if (skip_first && !topo.worker_cores.empty()) {
            topo.host_core = topo.worker_cores.front();
            topo.worker_cores.erase(topo.worker_cores.begin());
        }
        return topo;
    }

    // Hybrid CPU:
    std::vector<int> p_primaries;
    std::vector<int> p_siblings;
    std::vector<int> e_cores;

    for (const auto& cl : all_cpus) {
        if (cl.cap > mid_cap) {
            if (!cl.is_sibling) p_primaries.push_back(cl.cpu);
            else p_siblings.push_back(cl.cpu);
        } else {
            e_cores.push_back(cl.cpu);
        }
    }

    if (skip_first && !p_primaries.empty()) {
        topo.host_core = p_primaries.front();
        p_primaries.erase(p_primaries.begin());
    }

    for (int cpu : p_primaries) topo.worker_cores.push_back(cpu);
    for (int cpu : p_siblings) topo.worker_cores.push_back(cpu);
    if (affinity != CpuAffinity::PCores) {
        for (int cpu : e_cores) topo.worker_cores.push_back(cpu);
    }
    return topo;
}

CpuInfo cpu_info() {
    CpuInfo info;
    // /proc/cpuinfo lists every logical CPU; a core is one (physical id, core id) pair
    std::ifstream f("/proc/cpuinfo");
    std::set<std::pair<std::string, std::string>> cores;
    std::string line, pkg, core;
    const auto value = [](const std::string& l) {
        const size_t c = l.find(':');
        if (c == std::string::npos) return std::string();
        const size_t b = l.find_first_not_of(" \t", c + 1);
        return b == std::string::npos ? std::string() : l.substr(b);
    };
    const auto flush = [&] {
        if (!core.empty()) cores.insert({pkg, core});
        pkg.clear();
        core.clear();
    };
    while (std::getline(f, line)) {
        if (line.empty()) flush();
        else if (line.rfind("model name", 0) == 0 && info.name.empty()) info.name = value(line);
        else if (line.rfind("physical id", 0) == 0) pkg = value(line);
        else if (line.rfind("core id", 0) == 0) core = value(line);
    }
    flush();
    info.physical_cores = (int) cores.size();
    if (info.physical_cores == 0) info.physical_cores = (int) detect_cpu_topology(false).worker_cores.size();
    return info;
}

std::vector<std::vector<int>> cpu_l3_groups() {
    std::vector<std::vector<int>> groups;
    std::set<std::vector<int>> seen;
    std::vector<char> online, mark;
    if (!read_cpu_list("/sys/devices/system/cpu/online", online)) return groups;
    for (size_t c = 0; c < online.size(); ++c) {
        if (!online[c]) continue;
        // the cache whose level is 3 among the CPU's index<N> entries
        for (int idx = 0; idx < 8; ++idx) {
            const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index" + std::to_string(idx);
            std::ifstream lv(dir + "/level");
            int level = 0;
            if (!(lv >> level)) break;
            if (level != 3 || !read_cpu_list((dir + "/shared_cpu_list").c_str(), mark)) continue;
            std::vector<int> g;
            for (size_t k = 0; k < mark.size(); ++k)
                if (mark[k]) g.push_back((int) k);
            if (seen.insert(g).second) groups.push_back(std::move(g));
            break;
        }
    }
    return groups;
}

}  // namespace granite::platform
