# Platforms

Linux x64 with NVIDIA RTX 30-series Ampere cards (sm_86). The kernels are built for compute capability 8.6 only: CMake refuses
any other `CMAKE_CUDA_ARCHITECTURES`, and the engine refuses a card that is not sm_86 at start ([GPUs](configuration/gpus.md)).
CI builds the engine and runs the CPU tests; the GPU tests and the quality gate need a card.

| | Linux |
| --- | --- |
| OS | x86-64, AVX2 (AVX-512 used when present) |
| Compiler, build | GCC 13+, CMake 3.24+ |
| CUDA, Python | 13.0 or newer, 3.10+ |

## Driver

CUDA 13 needs an NVIDIA driver of the R580 branch or newer (580.95.05 for CUDA 13.0.2). Upstream found that an older 615
build made every reply loop endlessly and that 615.71.09 fixed it (#514): if output loops or looks garbled, update the driver
before anything else.

## Video

Video input loads FFmpeg 6, 7, 8 or 9 at run time (`libavformat`, `libavcodec`, `libavutil` and `libswscale`). Nothing of
FFmpeg is linked or built: a machine without those shared libraries still runs text and images, and the server reports
`video off` with the reason. NVDEC decodes frames when the loaded FFmpeg and the cards offer it; otherwise the CPU decodes
them.

## Platform code

OS code lives only in `src/platform/` and `include/granite/platform/`. Anywhere else there is no `__linux__`, `<sys/mman.h>`,
`<unistd.h>` or raw OS call (mmap, madvise, pread, pthread/affinity, fork/exec/pipe, dlopen, /proc or /sys reads).
`tools/check_platform_boundary.sh` enforces it, and refuses `_WIN32` and `_MSC_VER` everywhere. A missing call is added to
the platform layer with a test in `tests/platform/`. Paths are UTF-8 and go through the platform file calls.

granite supports Linux only: Windows, WSL2 and macOS are not supported.
