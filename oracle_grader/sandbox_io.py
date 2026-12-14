"""Stateful stdin/stdout mocks fixing LiveCodeBench testing_util.py's MockBuffer and MockStdinWithBuffer."""
from __future__ import annotations

import io
import sys
from typing import Iterator


class PatchedBuffer:
    """BytesIO-backed sys.stdin.buffer fixing testing_util.MockBuffer.readline() stuck on line 0."""

    def __init__(self, inputs: str) -> None:
        self._bio = io.BytesIO(inputs.encode("utf-8"))

    def read(self, size: int = -1) -> bytes:
        return self._bio.read(size)

    def readline(self, size: int = -1) -> bytes:
        return self._bio.readline(size)

    def readlines(self, hint: int = -1) -> list[bytes]:
        return self._bio.readlines(hint)

    def __iter__(self) -> Iterator[bytes]:
        return self

    def __next__(self) -> bytes:
        line = self._bio.readline()
        if not line:
            raise StopIteration
        return line


class PatchedStdinWithBuffer:
    """Iterable, stateful sys.stdin mock fixing `for line in sys.stdin:` (abc344_b) and buffer.readline()."""

    def __init__(self, inputs: str) -> None:
        self._sio = io.StringIO(inputs)
        self.buffer = PatchedBuffer(inputs)
        self.encoding = "utf-8"

    def read(self, size: int = -1) -> str:
        return self._sio.read(size)

    def readline(self, size: int = -1) -> str:
        return self._sio.readline(size)

    def readlines(self, hint: int = -1) -> list[str]:
        return self._sio.readlines(hint)

    def __iter__(self) -> Iterator[str]:
        return self

    def __next__(self) -> str:
        line = self._sio.readline()
        if not line:
            raise StopIteration
        return line

    def isatty(self) -> bool:
        return False


class _PatchedStdoutBuffer:
    """UTF-8 bytes buffer delegating `sys.stdout.buffer.write(b'...')` into PatchedStdoutCapture."""

    def __init__(self, sio: io.StringIO) -> None:
        self._sio = sio

    def write(self, data: bytes | bytearray | memoryview) -> int:
        raw = bytes(data)
        self._sio.write(raw.decode("utf-8", errors="replace"))
        return len(raw)

    def flush(self) -> None:
        self._sio.flush()


class _StringIOWithBuffer(io.StringIO):
    """StringIO exposing a `.buffer` interface for competitive-programming fast stdout."""

    def __init__(self) -> None:
        super().__init__()
        self.buffer = _PatchedStdoutBuffer(self)


class PatchedStdoutCapture:
    """Context manager capturing sys.stdout (text and `.buffer`) cleanly across Windows and Linux."""

    def __init__(self) -> None:
        self._prev = None
        self._sio = _StringIOWithBuffer()

    def __enter__(self) -> PatchedStdoutCapture:
        self._prev = sys.stdout
        sys.stdout = self._sio
        return self

    def __exit__(self, *args: object) -> None:
        if self._prev is not None:
            sys.stdout = self._prev

    def getvalue(self) -> str:
        return self._sio.getvalue()
