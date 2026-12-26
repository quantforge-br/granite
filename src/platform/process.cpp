// src/platform/process.cpp - see include/granite/platform/process.hpp.
#include "granite/platform/process.hpp"

#include "granite/core/progress.hpp"
#include "granite/platform/file.hpp"
#include "granite/platform/system.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include <execinfo.h>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

namespace granite::platform {

namespace {
/// argv as the exec and spawn calls want it: writable elements, terminated by a null.
std::vector<char*> c_argv(std::vector<std::string>& args) {
    std::vector<char*> av;
    av.reserve(args.size() + 1);
    for (std::string& s : args) av.push_back(s.data());
    av.push_back(nullptr);
    return av;
}

int exited(int status) {
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return -1;
}
}  // namespace

bool spawn_piped(const std::vector<std::string>& argv, const std::string& stderr_path, PipedChild& out,
                 std::string& err) {
    out = PipedChild{};
    if (argv.empty()) { err = "no program to start"; return false; }
    int in[2] = {-1, -1}, outp[2] = {-1, -1};
    const auto close_pipes = [&] {
        for (const int fd : {in[0], in[1], outp[0], outp[1]})
            if (fd >= 0) close(fd);
    };
    // an end on one of the standard descriptors (closed in this process) would be lost to the child's own
    const auto above_standard = [](int& fd) {
        if (fd > 2) return true;
        const int up = fcntl(fd, F_DUPFD, 3);
        if (up < 0) return false;
        close(fd);
        fd = up;
        return true;
    };
    if (pipe(in) != 0 || pipe(outp) != 0 || !above_standard(in[0]) || !above_standard(in[1]) ||
        !above_standard(outp[0]) || !above_standard(outp[1])) {
        close_pipes();
        err = "pipe failed";
        return false;
    }
    std::vector<std::string> store = argv;
    std::vector<char*> av = c_argv(store);
    const pid_t pid = fork();
    if (pid < 0) { close_pipes(); err = "fork failed"; return false; }
    if (pid == 0) {
        dup2(in[0], 0);
        dup2(outp[1], 1);
        const int lf = open(stderr_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (lf >= 0) dup2(lf, 2);
        if (lf > 2) close(lf);
        close_pipes();
        execv(store[0].c_str(), av.data());
        _exit(127);
    }
    close(in[0]);
    close(outp[1]);
    out.in_fd = in[1];
    out.out_fd = outp[0];
    out.child.id = (int64_t) pid;
    return true;
}

bool pipe_write_all(int fd, const void* data, size_t n) {
    const char* p = (const char*) data;
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::write(fd, p + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += (size_t) w;
    }
    return true;
}

int64_t pipe_read(int fd, void* dst, size_t n) {
    for (;;) {
        const ssize_t r = ::read(fd, dst, n);
        if (r < 0 && errno == EINTR) continue;
        return (int64_t) r;
    }
}

bool pipe_wait_readable(int fd, int timeout_ms) {
    pollfd p{fd, POLLIN, 0};
    const int r = ::poll(&p, 1, timeout_ms);
    return r != 0;   // an interrupted or failed poll lets the read report it
}

int child_wait(Child& c, int timeout_ms) {
    if (c.id <= 0) return -1;
    const bool block = timeout_ms < 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        int status = 0;
        const pid_t r = waitpid((pid_t) c.id, &status, block ? 0 : WNOHANG);
        if (r == (pid_t) c.id) {
            c.id = -1;   // reaped: a second wait would report the child as gone
            return exited(status);
        }
        if (r == 0) {   // still running, and the call was not told to wait for it
            if (std::chrono::steady_clock::now() >= deadline) return -1;
            const timespec every{0, 20 * 1000 * 1000};   // a look every 20 ms; a signal interrupts it, and it is looked at again
            (void) nanosleep(&every, nullptr);
            continue;
        }
        if (r < 0 && errno == EINTR) continue;
        return -1;   // ECHILD: there is nothing left to wait for
    }
}

void child_terminate(Child& c) {
    if (c.id > 0) (void) kill((pid_t) c.id, SIGTERM);
}

void child_kill(Child& c) {
    if (c.id > 0) (void) kill((pid_t) c.id, SIGKILL);
}

void child_close(Child& c) {
    c.id = -1;
}

namespace {
std::atomic<int64_t> g_stop_child{-1};   // the child a stop signal ends: the run's engine, while it is running
static_assert(std::atomic<int64_t>::is_always_lock_free, "a signal handler reads it");

void on_stop_signal(int) noexcept {
    if (const int64_t id = g_stop_child; id > 0) (void) kill((pid_t) id, SIGTERM);
    // The child has been told; this process does not wait for it to finish writing.
    ::_exit(130);
}
}  // namespace

void set_stop_child(const Child& c) { g_stop_child = c.id; }
void clear_stop_child() { g_stop_child = -1; }

void install_child_stop_signals() {
    (void) std::signal(SIGINT, on_stop_signal);
    (void) std::signal(SIGTERM, on_stop_signal);
}

void ignore_broken_pipe() {
    (void) std::signal(SIGPIPE, SIG_IGN);
}

namespace {
std::atomic<bool> g_crash_logged{false};

struct CrashBuf {
    char data[512];
    size_t n = 0;

    void putc(char c) noexcept {
        if (n + 1 < sizeof data) data[n++] = c;
    }
    void puts(const char* s) noexcept {
        if (s == nullptr) return;
        for (; *s != '\0' && n + 1 < sizeof data; ++s) data[n++] = *s;
    }
    void put_u64(uint64_t v) noexcept {
        char tmp[24];
        int k = 0;
        do {
            tmp[k++] = (char) ('0' + (v % 10));
            v /= 10;
        } while (v != 0);
        while (k > 0) putc(tmp[--k]);
    }
    void put_i64(int64_t v) noexcept {
        if (v < 0) {
            putc('-');
            put_u64((uint64_t) (-(v + 1)) + 1u);
        } else {
            put_u64((uint64_t) v);
        }
    }
    void put_hex(uint64_t v, int min_digits = 1) noexcept {
        static constexpr char kHex[] = "0123456789ABCDEF";
        char tmp[16];
        int k = 0;
        do {
            tmp[k++] = kHex[v & 0xf];
            v >>= 4;
        } while (v != 0 || k < min_digits);
        puts("0x");
        while (k > 0) putc(tmp[--k]);
    }
};

// `with_memory` is false in a signal handler: the reading opens and parses /proc files, which is not
// async-signal-safe.
void append_crash_stage(CrashBuf& b, bool with_memory) noexcept {
    const auto& p = granite::core::progress();
    const char* where = p.where.load(std::memory_order_relaxed);
    const int64_t detail = p.detail.load(std::memory_order_relaxed);
    const int64_t chunk = p.chunk.load(std::memory_order_relaxed);
    b.puts(" in ");
    b.puts(where != nullptr ? where : "unknown");
    if (detail >= 0) {
        b.puts(" (");
        b.put_i64(detail);
        b.putc(')');
    }
    if (chunk >= 0) {
        b.puts(" chunk ");
        b.put_i64(chunk);
    }
    if (!with_memory) return;
    const ProcessMemory pm = process_memory();
    if (pm.rss_mib > 0 || pm.avail_mib > 0) {
        b.puts(", ");
        b.put_u64(pm.rss_mib);
        b.puts(" MiB RSS, ");
        b.put_u64(pm.avail_mib);
        b.puts(" MiB RAM free");
    }
}

void write_crash_line(const CrashBuf& b) noexcept {
    const ssize_t r = ::write(STDERR_FILENO, b.data, b.n);
    (void) r;
}

void write_crash_backtrace() noexcept {
    void* frames[24]{};
    const int n = ::backtrace(frames, 24);
    if (n > 0) ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
}

void on_terminate() noexcept {
    if (!g_crash_logged.exchange(true, std::memory_order_relaxed)) {
        const char* what = "unknown exception";
        try {
            if (const std::exception_ptr ep = std::current_exception()) std::rethrow_exception(ep);
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {
        }
        CrashBuf b;
        b.puts("granite crash: error: unhandled exception (");
        b.puts(what);
        b.putc(')');
        append_crash_stage(b, true);
        b.putc('\n');
        write_crash_line(b);
        write_crash_backtrace();
    }
    std::abort();
}

const char* signal_name(int sig) noexcept {
    switch (sig) {
        case SIGSEGV: return "SIGSEGV";
        case SIGBUS: return "SIGBUS";
        case SIGILL: return "SIGILL";
        case SIGFPE: return "SIGFPE";
        default: return "signal";
    }
}

void on_crash_signal(int sig, siginfo_t* info, void*) noexcept {
    if (!g_crash_logged.exchange(true, std::memory_order_relaxed)) {
        CrashBuf b;
        b.puts("granite crash: error: ");
        b.puts(signal_name(sig));
        if (info != nullptr && info->si_code > 0 && info->si_addr != nullptr) {   // a fault, not a sent signal
            b.puts(" at ");
            b.put_hex((uintptr_t) info->si_addr);
        }
        append_crash_stage(b, false);
        b.putc('\n');
        write_crash_line(b);
        write_crash_backtrace();
    }
    (void) ::raise(sig);   // blocked until this returns, then the default action (SA_RESETHAND) ends the process
}
}  // namespace

void install_crash_handler() {
    (void) std::set_terminate(on_terminate);
    // backtrace() loads its unwinder on first use, which allocates: do it now, not in the handler
    void* warm[1];
    (void) ::backtrace(warm, 1);
    // a stack overflow of the calling thread faults with no stack left to run a handler on
    static char alt_stack[64 * 1024];
    stack_t ss{};
    ss.ss_sp = alt_stack;
    ss.ss_size = sizeof alt_stack;
    (void) ::sigaltstack(&ss, nullptr);
    struct sigaction sa{};
    sa.sa_sigaction = on_crash_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND | SA_ONSTACK;
    for (int sig : {SIGSEGV, SIGBUS, SIGILL, SIGFPE}) (void) sigaction(sig, &sa, nullptr);
}

void set_env(const std::string& name, const std::string& value) {
    setenv(name.c_str(), value.c_str(), 1);
}

int spawn_and_wait(const std::vector<std::string>& argv) {
    if (argv.empty()) { errno = EINVAL; return -1; }
    // The child's own exec failure has to reach the caller: posix_spawnp answers with the error the exec would have
    // returned.
    std::vector<std::string> args = argv;
    std::vector<char*> av = c_argv(args);
    pid_t pid = -1;
    const int e = posix_spawnp(&pid, args[0].c_str(), nullptr, nullptr, av.data(), environ);
    if (e != 0) { errno = e; return -1; }
    Child c;
    c.id = (int64_t) pid;
    return child_wait(c, -1);
}

int exec_replacing(const std::vector<std::string>& argv) {
    if (argv.empty()) { errno = EINVAL; return -1; }
    std::vector<std::string> args = argv;
    std::vector<char*> av = c_argv(args);
    execvp(args[0].c_str(), av.data());
    return -1;   // errno says why, and it is the caller's message
}

}  // namespace granite::platform
