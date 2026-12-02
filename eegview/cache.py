"""Thread-safe LRU caches bounded by total bytes or by entry count."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Callable


def nbytes(value: Any) -> int:
    """Rough size of a cached value: numpy arrays and bytes exactly, tuples/lists as the sum of their parts."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    n = getattr(value, "nbytes", None)
    if isinstance(n, int):
        return n
    if isinstance(value, (tuple, list)):
        return sum(nbytes(v) for v in value) + 64
    if isinstance(value, str):
        return len(value)
    return 256


class LRU:
    """Least-recently-used cache. With max_bytes the total size (by `size`) is bounded; with max_items the count.

    get_or_compute runs `compute` outside the cache lock, with one lock per key so concurrent requests for the same
    key compute it once."""

    def __init__(self, max_bytes: int | None = None, max_items: int | None = None,
                 size: Callable[[Any], int] = nbytes):
        self.max_bytes, self.max_items, self.size = max_bytes, max_items, size
        self._d: OrderedDict = OrderedDict()
        self._sizes: dict = {}
        self._total = 0
        self._lock = threading.Lock()
        self._key_locks: dict = {}

    def __len__(self) -> int:
        return len(self._d)

    @property
    def total_bytes(self) -> int:
        return self._total

    def get(self, key, default=None):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                return self._d[key]
        return default

    def __contains__(self, key) -> bool:
        with self._lock:
            return key in self._d

    def put(self, key, value) -> None:
        s = self.size(value) if self.max_bytes is not None else 0
        with self._lock:
            if key in self._d:
                self._total -= self._sizes.pop(key)
                del self._d[key]
            if self.max_bytes is not None and s > self.max_bytes:
                return  # larger than the whole cache: do not keep it
            self._d[key] = value
            self._sizes[key] = s
            self._total += s
            while self._d and ((self.max_bytes is not None and self._total > self.max_bytes)
                               or (self.max_items is not None and len(self._d) > self.max_items)):
                k, _ = self._d.popitem(last=False)
                self._total -= self._sizes.pop(k)

    def get_or_compute(self, key, compute: Callable[[], Any]):
        hit = self.get(key, _MISSING)
        if hit is not _MISSING:
            return hit
        with self._lock:
            kl = self._key_locks.setdefault(key, threading.Lock())
        with kl:
            hit = self.get(key, _MISSING)
            if hit is not _MISSING:
                return hit
            try:
                value = compute()
                self.put(key, value)
                return value
            finally:
                with self._lock:
                    self._key_locks.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._sizes.clear()
            self._total = 0


_MISSING = object()
