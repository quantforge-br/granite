"""An engine that a tool starts as `--serve`: its flags and its life, for the checks that compare engines (greedy_identity,
batch_identity, ppl_gate, long_copy).

    with open("engine.log", "w") as log, Engine([engine, "--serve", *args], log) as eng:
        eng.send("GEN 4 temperature=0 1,2,3")
        line = eng.read()
        eng.quit()

The engine is gone when the block ends, whatever ended it: the next one needs its memory.
"""
from __future__ import annotations

import subprocess
from typing import IO

EXIT_S = 60   # how long an engine may take to end once its input is closed


class EngineError(RuntimeError):
    """The engine exited, or did not when it was told to."""


def set_args(args: list[str], extra: list[str]) -> list[str]:
    """`args` with each flag of `extra` replacing the same flag (and its value) in `args`, or added."""
    out = list(args)
    i = 0
    while i < len(extra):
        flag = extra[i]
        has_value = i + 1 < len(extra) and not extra[i + 1].startswith("--")
        value = [extra[i + 1]] if has_value else []
        if flag in out:
            j = out.index(flag)
            old_has_value = j + 1 < len(out) and not out[j + 1].startswith("--")
            out[j:j + 1 + old_has_value] = [flag, *value]
        else:
            out += [flag, *value]
        i += 1 + has_value
    return out


class Engine:
    """Starts `cmd` with its stderr in `log` and returns once the engine is ready. The caller opens and closes `log`."""

    def __init__(self, cmd: list[str], log: IO[str]):
        log.flush()   # what the caller wrote stands before what the engine writes
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        try:
            while not (line := self.p.stdout.readline()).startswith("READY"):
                if not line:
                    raise EngineError("the engine exited before READY")
        except BaseException:
            self._kill()   # an engine that loads does not read its input
            raise

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *_) -> None:
        try:
            self.p.communicate(timeout=EXIT_S)   # closes the engine's input, which ends it
        except BaseException as e:
            self._kill()
            if not isinstance(e, subprocess.TimeoutExpired):
                raise

    def _kill(self) -> None:
        self.p.kill()
        self.p.wait()
        for pipe in (self.p.stdin, self.p.stdout):
            try:
                pipe.close()
            except BrokenPipeError:
                pass

    def send(self, line: str) -> None:
        try:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
        except BrokenPipeError:
            raise EngineError("the engine exited") from None

    def read(self) -> str:
        line = self.p.stdout.readline()
        if not line:
            raise EngineError("the engine exited")
        return line.rstrip("\n")

    def quit(self, timeout: float = 120) -> None:
        """Tells the engine to end and waits until it did."""
        self.send("QUIT")
        try:
            self.p.wait(timeout)
        except subprocess.TimeoutExpired:
            raise EngineError(f"the engine still runs {timeout:g} s after QUIT") from None
