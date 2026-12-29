// tests/program/engine_session_test.cpp - Engine::start against a stand-in engine (this binary run with --serve): an
// error-marked log line during a healthy start does not fail it, an engine that exits before READY does, with its
// error lines in the reason. Also the default engine and fixtures paths and the community refusal of engine flags and the
// spelling of depths. CPU only.
#include "granite/program/engine_session.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what, const std::string& got = "") {
    std::printf("engine_session %-58s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) std::printf("  got: [%s]\n", got.c_str());
    failures |= !ok;
}

// The stand-in: `--serve ok` logs a warning and an error line, then serves; `--serve die` logs an error line and exits.
int stand_in(const std::string& mode) {
    std::fprintf(stderr, "granite serve: warning: a copy was skipped\n");
    std::fprintf(stderr, "granite serve: error: a swap failed (layer 3)\n");
    std::fflush(stderr);
    if (mode == "die") return 1;
    std::printf("INFO batch_slots=1\nREADY 4096 stop\n");
    std::fflush(stdout);
    for (std::string line; std::getline(std::cin, line);)
        if (line.rfind("QUIT", 0) == 0) break;
    return 0;
}

std::string read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--serve") == 0) return stand_in(argv[2]);
    check(granite::program::fixture_vocab_refusal(120831, 120832, "d").empty(), "fixtures inside the vocabulary run");
    check(granite::program::fixture_vocab_refusal(248069, 0, "d").empty(), "an unknown vocabulary refuses nothing");
    check(granite::program::fixture_vocab_refusal(248069, 120832, "d").find("token id 248069, past this model's vocabulary of 120832") != std::string::npos,
          "fixtures of another tokenizer are refused by id and vocabulary");

    const std::string self = std::filesystem::absolute(argv[0]).string();
    const std::string dir = std::filesystem::temp_directory_path().string();
    {
        const std::string log = dir + "/engine_session_test_ok.log";
        granite::program::Engine e;
        std::string err;
        const bool up = e.start(self, {"ok"}, log, err);
        check(up, "an error line in a healthy start does not fail it", err);
        check(e.info["batch_slots"] == "1", "the INFO line is read", e.info["batch_slots"]);
        e.stop();
        check(read_all(log).find("error: a swap failed") != std::string::npos, "the error line is in the log");
        std::filesystem::remove(log);
    }
    {
        const std::string log = dir + "/engine_session_test_die.log";
        granite::program::Engine e;
        std::string err;
        const bool up = e.start(self, {"die"}, log, err);
        check(!up, "an engine that exits before READY fails the start");
        check(err.find("the engine exited before READY") == 0, "the reason says so", err);
        check(err.find("error: a swap failed (layer 3)") != std::string::npos, "the reason carries the error line", err);
        check(err.find("warning:") == std::string::npos, "the reason leaves the warning out", err);
        std::filesystem::remove(log);
    }
    {   // the engine and fixtures a program uses without --engine / --fixtures
        namespace fs = std::filesystem;
        const fs::path top = fs::path(dir) / "engine_session_test_install";
        fs::remove_all(top);
        fs::create_directories(top / "bin");
        const std::string bench = (top / "bin" / "granite-bench").string(), built = "/build/bin/granite";
        check(granite::program::default_engine(bench, built) == built, "no engine beside the program: the build's");
        std::ofstream((top / "bin" / "granite").string()) << "x";
        fs::permissions(top / "bin" / "granite", fs::perms::owner_all);
        const std::string got = granite::program::default_engine(bench, built);
        check(got == (top / "bin" / "granite").string(), "the engine beside the program", got);
        check(granite::program::default_engine("", built) == built, "a program that cannot name itself: the build's");
        check(granite::program::default_fixtures(top.string(), "/build/data/bench") == "/build/data/bench",
              "no data/bench in the install: the build's fixtures");
        fs::create_directories(top / "data" / "bench");
        check(granite::program::default_fixtures(top.string(), "/build/data/bench") == (top / "data" / "bench").string(),
              "the install's data/bench");
        fs::remove_all(top);
    }
    {   // --community and engine flags
        using granite::program::community_refusal;
        std::string got = community_refusal({"--kv", "fp16"});
        check(got == "--community runs the fixed preset: --kv would make the row incomparable", "an engine flag is refused by name", got);
        got = community_refusal({});
        check(got == "--community runs the fixed preset: an engine flag would make the row incomparable", "and without one", got);
    }
    {   // -p's depths
        using granite::program::parse_depth;
        long long n = 0;
        check(parse_depth("16384", n) && n == 16384 && parse_depth("32k", n) && n == 32768 && parse_depth("1.5K", n) && n == 1536,
              "a depth in tokens and in k");
        check(parse_depth("262k", n) && n == 262144, "262k names the context");
        bool none = true;
        for (const char* bad : {"", "k", "0", "-1", "-1k", "0k", "8kk", "infk", "nank", "1e300k"}) none = none && !parse_depth(bad, n);
        check(none, "what is no depth is refused");
    }
    return failures ? 1 : 0;
}
