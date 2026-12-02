"""Frames on a byte stream (API.md, worker protocol): uint32 LE JSON length, uint32 LE payload length, JSON, payload."""

from __future__ import annotations

import json
import struct
from typing import BinaryIO

MAX_JSON = 1 << 30
MAX_PAYLOAD = 1 << 31


def encode(obj: dict, payload: bytes = b"") -> bytes:
    j = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return struct.pack("<II", len(j), len(payload)) + j + bytes(payload)


def _read_exact(f: BinaryIO, n: int) -> bytes | None:
    chunks, got = [], 0
    while got < n:
        b = f.read(n - got)
        if not b:
            return None
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def read(f: BinaryIO) -> tuple[dict, bytes] | None:
    """The next frame, or None at a clean end of stream. Raises ValueError on a truncated or malformed frame."""
    head = _read_exact(f, 8)
    if head is None:
        return None
    n, m = struct.unpack("<II", head)
    if n > MAX_JSON or m > MAX_PAYLOAD:
        raise ValueError(f"frame too large ({n} + {m} bytes)")
    j = _read_exact(f, n)
    p = _read_exact(f, m) if m else b""
    if j is None or p is None:
        raise ValueError("stream ended inside a frame")
    return json.loads(j.decode("utf-8")), p
