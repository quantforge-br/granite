"""Start the engine so that it ends with the server, however the server ends.

The server's own path is graceful (QUIT, wait, terminate, kill). This is the guarantee behind it for the cases where
none of that runs: SIGKILL, a crash, a closed console, also while the model is still loading.

* The child gets PR_SET_PDEATHSIG = SIGKILL. The kernel ties the signal to the thread that forked the child, not to
  the process, so every start is made by one long-lived anchor thread; a request thread that starts an engine and then
  finishes would otherwise take the engine down with it.
* The child gets its own process group, so a terminal Ctrl+C reaches the server only, which then ends the engine the
  clean way.
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import os
import queue
import signal
import subprocess
import threading

PR_SET_PDEATHSIG = 1
try:
    _prctl = ctypes.CDLL(None, use_errno=True).prctl
    _prctl.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
except (OSError, AttributeError):
    _prctl = None


class _Anchor:
    """A thread that lives as long as the process and makes every start, so the death signal's parent is it."""

    def __init__(self) -> None:
        self._jobs: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, name="engine-anchor", daemon=True).start()

    def _run(self) -> None:
        while True:
            fn, future = self._jobs.get()
            try:
                future.set_result(fn())
            except BaseException as exc:  # noqa: BLE001 - handed to the caller
                future.set_exception(exc)

    def call(self, fn):
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._jobs.put((fn, future))
        return future.result()


_anchor: _Anchor | None = None
_anchor_lock = threading.Lock()


def _the_anchor() -> _Anchor:
    global _anchor
    with _anchor_lock:
        if _anchor is None:
            _anchor = _Anchor()
        return _anchor


def _child_setup(parent: int, then=None):
    """The child's preexec function: its own process group, and SIGKILL when the starting thread ends."""
    def run() -> None:
        os.setpgid(0, 0)
        if _prctl is not None:
            _prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
            if os.getppid() != parent:                  # the parent died between fork and prctl
                os.kill(os.getpid(), signal.SIGKILL)
        if then is not None:
            then()
    return run


def popen(args, **kw) -> subprocess.Popen:
    """``subprocess.Popen(args, **kw)`` for a process that must not outlive the server."""
    kw["preexec_fn"] = _child_setup(os.getpid(), kw.get("preexec_fn"))
    return _the_anchor().call(lambda: subprocess.Popen(args, **kw))
