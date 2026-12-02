"""Recording listings for /api/recordings (local side).

Remote datasets: the worker's complete listing (op `listing`) is kept on disk under $EEGVIEW_CACHE (default
~/.cache/eegview/), one gzip JSON file per dataset keyed by a hash of the entry's root, glob, exclude, format and
host, and reused for `listing_ttl_days` (default 14). A dataset marked `restricted` keeps its listing in this
process's memory only: nothing about it is read from or written to that directory. Pages are then cut here (same
filter, natural order and paging as the worker), and only the durations of the returned page are asked of the
worker (op `page_info`). Nothing is ever written on the remote machine.

A listing that is not ready (no cache yet for a remote dataset, or a local walk taking longer than 2 s) is built in
a background thread, and requests get a "building" reply at once instead of waiting.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import zlib
from pathlib import Path

from .errors import Offline, ServiceError
from .service import dataset_key
from .sources import page, unpack_items

DEFAULT_TTL_DAYS = 14.0
DEFAULT_LISTING_TIMEOUT_S = 900.0
LOCAL_WAIT_S = 2.0
KEY_FIELDS = ("root", "glob", "exclude", "format", "host")
CACHE_VERSION = 1


def cache_dir() -> Path:
    env = os.environ.get("EEGVIEW_CACHE")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "eegview"


def listing_key(entry: dict) -> str:
    return hashlib.sha1(json.dumps({k: entry.get(k) for k in KEY_FIELDS}, sort_keys=True,
                                   default=str).encode()).hexdigest()[:20]


def cache_path(entry: dict) -> Path:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(entry.get("id", "dataset")))
    return cache_dir() / f"listing-{name}-{listing_key(entry)}.json.gz"


def write_cache(entry: dict, items: list, made: float) -> Path:
    from .sources import pack_items
    d = cache_dir()
    d.mkdir(parents=True, exist_ok=True)
    p = cache_path(entry)
    doc = {"version": CACHE_VERSION, "key": listing_key(entry), "dataset": entry.get("id"), "made": made,
           "entry": {k: entry.get(k) for k in KEY_FIELDS}, "items": pack_items(items)}
    fd, tmp = tempfile.mkstemp(prefix=".listing-", suffix=".tmp", dir=str(d))
    try:
        with os.fdopen(fd, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
            f.write(json.dumps(doc, separators=(",", ":")).encode("utf-8"))
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return p


def read_cache(entry: dict) -> tuple | None:
    """(items, made) from the cache file, or None when there is none or it is unreadable or for another entry."""
    p = cache_path(entry)
    try:
        with gzip.open(p, "rb") as f:
            doc = json.loads(f.read().decode("utf-8"))
        if doc.get("version") != CACHE_VERSION or doc.get("key") != listing_key(entry):
            return None
        return unpack_items(doc["items"]), float(doc["made"])
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return None


def ttl_s(entry: dict) -> float:
    return float(entry.get("listing_ttl_days") or DEFAULT_TTL_DAYS) * 86400.0


def listing_timeout_s(entry: dict) -> float:
    v = entry.get("listing_timeout_s") or os.environ.get("EEGVIEW_LISTING_TIMEOUT_S")
    return float(v) if v else DEFAULT_LISTING_TIMEOUT_S


class _Job:
    def __init__(self):
        self.started = time.time()
        self.done = threading.Event()
        self.error = None


def building(offset: int, job: _Job) -> dict:
    return {"total": None, "offset": offset, "items": [],
            "listing": {"state": "building", "elapsed_s": round(time.time() - job.started, 1)}}


class Listings:
    """`backend(entry)` gives the entry's backend (remote ones take handle(op, entry, args, timeout=...)),
    `worker_entry(entry)` what the service sees, `service` the local Service."""

    def __init__(self, backend, worker_entry, service):
        self.backend = backend
        self.worker_entry = worker_entry
        self.service = service
        self._lock = threading.Lock()
        self._jobs: dict = {}
        self._ready: dict = {}  # remote listing key -> (items, made)

    def recordings(self, entry: dict, q: str | None, offset: int, limit: int, refresh: bool = False) -> dict:
        if entry.get("host"):
            return self._remote(entry, q, offset, limit, refresh)
        return self._local(entry, q, offset, limit, refresh)

    # -- jobs --
    def _start(self, key, fn) -> _Job:
        """The running job for key, or a new one running fn in a thread."""
        with self._lock:
            job = self._jobs.get(key)
            if job is not None and not job.done.is_set():
                return job
            job = _Job()
            self._jobs[key] = job

        def run():
            try:
                fn()
            except BaseException as e:  # reported to the next request
                job.error = e
            finally:
                job.done.set()
        threading.Thread(target=run, daemon=True, name=f"listing-{key}").start()
        return job

    def _finished(self, key) -> _Job | None:
        """Pop and return the job for key when it has finished."""
        with self._lock:
            job = self._jobs.get(key)
            if job is not None and job.done.is_set():
                del self._jobs[key]
                return job
        return None

    def _running(self, key) -> _Job | None:
        with self._lock:
            job = self._jobs.get(key)
            return job if job is not None and not job.done.is_set() else None

    # -- local datasets: in-memory listing, "building" when the walk takes longer than 2 s --
    def _local(self, entry, q, offset, limit, refresh):
        went = self.worker_entry(entry)
        src = self.service.source(went)
        key = ("local", dataset_key(went))
        if self._running(key) is None:
            done = self._finished(key)
            if done is not None and done.error is not None and not refresh:
                raise done.error  # once; the next request walks again
            if refresh:
                src.invalidate()
            elif src.listed():
                res = src.list(q, offset, limit)
                res["listing"] = {"state": "ready"}
                return res
        job = self._start(key, src.items)
        job.done.wait(max(0.0, LOCAL_WAIT_S - (time.time() - job.started)))
        if not job.done.is_set():
            return building(offset, job)
        self._finished(key)
        if job.error is not None:
            raise job.error
        res = src.list(q, offset, limit)
        res["listing"] = {"state": "ready"}
        return res

    # -- remote datasets: listing cached on disk, page details from the worker --
    def _remote(self, entry, q, offset, limit, refresh):
        key = listing_key(entry)
        now = time.time()
        job = self._running(key)
        if job is not None:  # a build (or rebuild) is under way: every request waits for it
            return building(offset, job)
        if not refresh:
            with self._lock:
                mem = self._ready.get(key)
            if mem is None and not entry.get("restricted"):
                mem = read_cache(entry)
                if mem is not None:
                    with self._lock:
                        self._ready[key] = mem
            if mem is not None and now - mem[1] <= ttl_s(entry):
                return self._serve(entry, mem, q, offset, limit)
        done = self._finished(key)
        if done is not None and done.error is not None:
            raise done.error  # once; the next request starts again
        if done is not None and not refresh:
            with self._lock:
                mem = self._ready.get(key)
            if mem is not None:
                return self._serve(entry, mem, q, offset, limit)
        be = self.backend(entry)
        st, note = be.status() if hasattr(be, "status") else ("ok", "")
        if st == "offline":
            raise Offline(note)
        if refresh:
            with self._lock:
                self._ready.pop(key, None)

        def build():
            res, payload = be.handle("listing", self.worker_entry(entry), {"refresh": 1 if refresh else 0},
                                     timeout=listing_timeout_s(entry))
            doc = json.loads(zlib.decompress(payload).decode("utf-8"))
            items = unpack_items(doc["items"])
            made = time.time()
            if not entry.get("restricted"):
                write_cache(entry, items, made)
            with self._lock:
                self._ready[key] = (items, made)
        return building(offset, self._start(key, build))

    def _serve(self, entry, mem, q, offset, limit) -> dict:
        items, made = mem
        res = page(items, q, offset, limit)
        res["listing"] = {"state": "ready", "age_s": round(time.time() - made, 1)}
        need = [it["id"] for it in res["items"] if it.get("duration_s") is None]
        if need:
            try:
                info, _ = self.backend(entry).handle("page_info", self.worker_entry(entry), {"ids": need},
                                                     timeout=60.0)
                got = info.get("items") or {}
                for it in res["items"]:
                    v = got.get(it["id"])
                    if v:
                        for k in ("duration_s", "has_annotations"):
                            if v.get(k) is not None:
                                it[k] = v[k]
            except ServiceError as e:  # offline, timed out: the page still comes back, durations null
                res["listing"]["note"] = str(e)
        return res
