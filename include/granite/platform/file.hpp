// include/granite/platform/file.hpp - the file calls the engine makes. A path is UTF-8 everywhere in the engine.
//
// The read and seek helpers keep the shape of the calls they stand in for: `pread` reads at most one chunk, so a
// short count is normal and the caller loops; `fseek64` and `file_fd` answer the question "how do I spell a 64-bit
// seek / a stream's descriptor here", which the expert files need because they are larger than 4 GiB.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace granite::platform {

/// Opens `path` as `mode` spells it ("rb", "wb", "ab"). nullptr on failure. `mode` is passed through as given: text
/// or binary stays the caller's choice, because the serve protocol and the dump files depend on which one they get.
std::FILE* open_file_utf8(const std::string& path, const std::string& mode);

/// Opens `path` read-only and binary, for positional reads. A descriptor; -1 on failure, with errno set.
int open_fd_utf8(const std::string& path);

/// Closes a descriptor, from `open_fd_utf8` or any other open.
void close_fd(int fd);

/// The absolute form of `path`, resolved against the directory tree. False when it does not exist or is too long.
bool absolute_path(const std::string& path, std::string& out);

/// Makes `path` the process's working directory. 0 on success, -1 on failure with errno set.
int set_working_dir(const std::string& path);

/// Whether `path` names a file this process may run.
bool path_executable(const std::string& path);

/// This executable's own path, as the OS knows it; empty when the OS does not say.
std::string module_path();

/// The directory above the one holding this executable, with no trailing separator: the top of the source tree for a
/// build (`bin/` is under it) and of an unpacked release, where `serve/`, `tools/`, `data/` and `.venv/` are. Empty when
/// the OS does not name the executable.
std::string install_root();

/// The directory for scratch files, with no trailing separator.
std::string temp_dir();

/// Reads up to `n` bytes at the absolute offset `off` into `dst`, without moving any file position. Returns the
/// bytes read (0 at the end of the file), or -1 on failure with errno set as pread(2) does.
/// A count short of `n` is not an error and every caller loops over it.
int64_t pread(int fd, void* dst, size_t n, uint64_t off);

/// Reads exactly `n` bytes at `off` by looping over `pread`'s short counts, a read a signal interrupted before it
/// transferred anything being restarted. False when the file ends first or a read fails.
bool pread_all(int fd, void* dst, uint64_t n, uint64_t off);

/// The size of the regular file at `path`, in bytes. False for anything else - a missing file, a directory.
bool file_size(const std::string& path, uint64_t& out);
/// The size of the file open as `fd`, whatever its name leads to by now.
bool file_size(int fd, uint64_t& out);

/// The 64-bit seek for a stream: an expert file is larger than 4 GiB, so a 32-bit seek would wrap. Returns what the
/// system's seek returns: 0 on success, nonzero on failure.
int fseek64(std::FILE* f, int64_t off, int whence = SEEK_SET);

/// The descriptor a std::FILE was opened on (read-ahead advice is asked of the file, not the stream).
int file_fd(std::FILE* f);

/// Asks the OS to release what it is holding for [off, off + bytes) of an open descriptor; a `bytes` of 0 is the
/// rest of the file, which is what the one caller that uses it asks for. A hint, never an error.
void advise_dontneed(int fd, uint64_t off, uint64_t bytes);

/// A descriptor on the same open file as `fd`, whose reads bypass the OS cache: the caller's buffer gets the bytes
/// as the drive gives them, so a large fill neither copies them through the cache nor evicts anything to do it.
/// The reads through it have to be aligned - buffer address, file offset and count to the device's block size.
/// -1 where the file system refuses such a descriptor, which is the caller's signal to read the same bytes some other
/// way. `close_fd` lets go of it.
int open_unbuffered(int fd);

/// The same for a path: the descriptor `open_unbuffered(fd)` would give for an already-open file, opened from the
/// path in the first place. -1 where the file system refuses such a descriptor, and the caller opens the file ordinarily
/// instead.
int open_unbuffered(const std::string& path);

/// Creates or truncates `path` for writing, readable and writable by its owner only. A descriptor for `pwrite_all`;
/// -1 on failure.
int open_write_utf8(const std::string& path);

/// The same with writes that bypass the OS cache: buffer address, offset and count aligned to 4096. -1 where the
/// file system refuses such a descriptor, and the caller writes through `open_write_utf8` instead.
int open_write_unbuffered(const std::string& path);

/// Writes exactly `n` bytes at `off`, looping over short writes. False when a write fails.
bool pwrite_all(int fd, const void* src, uint64_t n, uint64_t off);

/// Waits until what was written through `fd` is on the device. False when the OS reports a failure.
bool sync_fd(int fd);

/// Creates `path` and its missing parents, each one owner-only; existing directories keep their
/// mode. True when the directory exists afterwards.
bool make_dirs(const std::string& path);

/// A regular file in a directory: its name (no directory part), size and last write time (seconds on the file
/// system's clock, `file_time_now` the same clock's present: only differences of two times mean something).
struct DirFile {
    std::string name;
    uint64_t bytes = 0;
    int64_t mtime = 0;
};
/// The regular files directly in `dir`. False when the directory cannot be read.
bool list_files(const std::string& dir, std::vector<DirFile>& out);

/// Moves `from` to `to`, replacing a file already there, in one step on the same volume.
bool rename_replace(const std::string& from, const std::string& to);

/// Deletes a file. True when it is gone afterwards.
bool remove_file(const std::string& path);

/// Sets a file's last write time to now. False when the file cannot be touched.
bool touch_file(const std::string& path);

/// A file's last write time in nanoseconds; 0 when it has none to give.
int64_t file_time(const std::string& path);

/// The present on the clock `list_files` gives write times on, in seconds.
int64_t file_time_now();

/// Bytes this process may still write on the volume that holds `path`; 0 when the OS does not say.
uint64_t disk_free_bytes(const std::string& path);

}  // namespace granite::platform
