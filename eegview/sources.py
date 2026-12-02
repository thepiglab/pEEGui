"""Recordings of every supported format behind one interface, and per-format listing of a dataset's recordings.

A Recording reads samples on its base grid (the most common sampling rate among its signal channels, the higher one
on a tie): channels stored at another rate are linearly interpolated onto it, and samples outside the recording are
NaN. Amplitudes are microvolts for EEG/EOG/ECG/EMG channels and the file's own unit otherwise.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import threading
import time
import zipfile
from collections import Counter
from pathlib import PurePosixPath

import numpy as np

from . import edf as edfmod
from .cache import LRU
from .errors import BadRequest, NotFound, ServiceError
from .montage import guess_kind

FORMATS = ("edf", "zip-edf", "store", "hms", "synthetic")
DEFAULT_GLOBS = ("**/*.edf", "**/*.bdf")
LISTING_TTL_S = 300.0
ZIP_MEMBER_CACHE = LRU(max_bytes=512 << 20)
PARQUET_CACHE = LRU(max_bytes=512 << 20)
_HEADER_CACHE = LRU(max_items=100_000)


def natural_key(s: str) -> tuple:
    return tuple(int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s))


def glob_regex(pattern: str) -> re.Pattern:
    """Glob with ** (any number of directories), * and ? (within one path part); case-insensitive."""
    out, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
            continue
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            j = pattern.find("]", i + 1)
            if j > i:
                out.append("[" + pattern[i + 1:j].replace("\\", "\\\\") + "]")
                i = j + 1
                continue
            out.append(re.escape(c))
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("^" + "".join(out) + "$", re.IGNORECASE)


class Matcher:
    """Include globs (matched on the path relative to the root) and exclude globs (on the path, or on the base name
    when the pattern has no '/')."""

    def __init__(self, globs, excludes):
        if isinstance(globs, str):
            globs = [globs]
        globs = list(globs or DEFAULT_GLOBS)
        if isinstance(excludes, str):
            excludes = [excludes]
        self.globs = globs
        self.inc = [glob_regex(g) for g in globs]
        self.exc = [(("/" in e), glob_regex(e)) for e in (excludes or [])]

    def __call__(self, rel: str) -> bool:
        if not any(r.match(rel) for r in self.inc):
            return False
        base = rel.rsplit("/", 1)[-1]
        return not any(r.match(rel if full else base) for full, r in self.exc)


def walk(root: str, match: Matcher) -> list:
    """Paths (relative, '/'-separated) of the files under root that `match` accepts, read with os.scandir and no
    stat per file (directory entries carry their type). Hidden directories are skipped. Unsorted.

    When no include glob has '**', every glob has a fixed depth: the walk descends only into directories whose name
    matches some glob's part at that depth, never deeper than the deepest glob, and tests files only at a depth
    where some glob ends. The result equals matching every path of a full walk."""
    out: list = []
    guided = not any("**" in g for g in match.globs)
    parts = [[glob_regex(p).match for p in g.split("/")] for g in match.globs] if guided else []
    depth_max = max((len(p) for p in parts), default=0)
    # per depth: matchers for directories to enter and for files to test
    dir_m = [[p[d] for p in parts if len(p) > d + 1] for d in range(depth_max)]
    file_m = [[p[d] for p in parts if len(p) == d + 1] for d in range(depth_max)]
    accept = match.__call__
    append = out.append

    def rec(d: str, rel: str, depth: int) -> None:
        try:
            it = os.scandir(d)
        except OSError:
            return
        dirs = []
        with it:
            if guided:
                dm, fm = dir_m[depth], file_m[depth]
                for e in it:
                    name = e.name
                    try:
                        is_dir = e.is_dir()
                    except OSError:
                        continue
                    if is_dir:
                        if dm and name[0] != "." and any(m(name) for m in dm):
                            dirs.append(e)
                    elif fm and any(m(name) for m in fm):
                        r = rel + name
                        if accept(r):
                            append(r)
            else:
                for e in it:
                    try:
                        is_dir = e.is_dir()
                    except OSError:
                        continue
                    if is_dir:
                        if e.name[0] != ".":
                            dirs.append(e)
                    else:
                        r = rel + e.name
                        if accept(r):
                            append(r)
        for e in dirs:
            rec(e.path, rel + e.name + "/", depth + 1)

    rec(root, "", 0)
    return out


def safe_rel(rid: str) -> str:
    """Reject recording ids that leave the dataset root."""
    if not isinstance(rid, str) or not rid or "\x00" in rid:
        raise BadRequest("missing or invalid recording id")
    p = PurePosixPath(rid.replace("\\", "/"))
    if p.is_absolute() or any(part == ".." for part in p.parts):
        raise BadRequest(f"recording id {rid!r} leaves the dataset root")
    return str(p)


def base_rate(rates: list, kinds: list | None = None) -> float:
    """The most common rate (the higher on a tie) among the EEG channels; without EEG channels, among the other
    biopotential channels (EOG, ECG, EMG); without those, among all. A few 1 Hz housekeeping channels (Sleep-EDF's
    temperature, respiration, event marker) must not set the grid of the EEG."""
    kinds = kinds or ["other"] * len(rates)
    for group in (("eeg",), ("eog", "ecg", "emg"), None):
        sel = [float(r) for r, k in zip(rates, kinds) if r and r > 0 and (group is None or k in group)]
        if sel:
            c = Counter(round(r, 6) for r in sel)
            return max(c.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return 0.0


def item(rid: str, duration=None, has_annotations=None, group: str | None = None, name: str | None = None) -> dict:
    p = PurePosixPath(rid)
    stem = p.name
    for ext in (".edf", ".bdf", ".npy", ".parquet"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    parent = "" if str(p.parent) == "." else str(p.parent)
    return {"id": rid, "name": name or stem, "group": group if group is not None else parent,
            "duration_s": duration, "has_annotations": has_annotations}


def pack_items(items: list) -> list:
    """Listing items as compact rows [id, group or None when derivable from the id, duration_s, has_annotations]
    (name is always derivable)."""
    rows = []
    for it in items:
        g = it.get("group")
        rows.append([it["id"], None if g == item(it["id"])["group"] else g, it.get("duration_s"),
                     it.get("has_annotations")])
    return rows


def unpack_items(rows: list) -> list:
    return [item(r[0], r[2], r[3], group=r[1]) for r in rows]


def page(items: list, q: str | None, offset: int, limit: int) -> dict:
    terms = (q or "").lower().split()
    if terms:  # every whitespace-separated term must be in the id
        items = [it for it in items if all(t in it["id"].lower() for t in terms)]
    offset = max(0, int(offset or 0))
    limit = max(0, min(int(limit if limit is not None else 200), 5000))
    return {"total": len(items), "offset": offset, "items": [dict(it) for it in items[offset: offset + limit]]}


# ---------------------------------------------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------------------------------------------
class Recording:
    """Base class. Subclasses set labels, kinds, units, rates, n_samples, fs and implement _read."""

    fmt = "?"

    def __init__(self, source, rid: str):
        self.source = source
        self.id = rid
        self.name = item(rid)["name"]
        self.labels: list = []
        self.kinds: list = []
        self.units: list = []
        self.rates: list = []
        self.fs = 0.0
        self.n_samples = 0
        self.start = None
        self.patient = ""
        self.equipment = ""
        self.notes: list = []
        self.path = None  # filesystem path of the recording file, when it has one
        self.meta: dict = {}

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs if self.fs > 0 else 0.0

    @property
    def channels(self) -> list:
        return [{"name": lab, "kind": k, "unit": u, "fs": r}
                for lab, k, u, r in zip(self.labels, self.kinds, self.units, self.rates)]

    def info(self) -> dict:
        return {"format": self.fmt, "patient": self.patient, "equipment": self.equipment, "notes": list(self.notes)}

    def read_samples(self, s0: int, s1: int, idx=None) -> np.ndarray:
        """float32 [len(idx), s1 - s0] on the base grid; NaN outside [0, n_samples)."""
        if idx is None:
            idx = range(len(self.labels))
        idx = [int(i) for i in idx]
        s0, s1 = int(s0), int(s1)
        out = np.full((len(idx), max(0, s1 - s0)), np.nan, np.float32)
        lo, hi = max(0, s0), min(self.n_samples, s1)
        if hi > lo and idx:
            out[:, lo - s0: hi - s0] = self._read(lo, hi, idx)
        return out

    def read(self, t0: float, t1: float, idx=None) -> np.ndarray:
        """Samples of [t0, t1) seconds on the base grid (sample k is at k / fs)."""
        s0 = int(math.ceil(t0 * self.fs - 1e-9))
        s1 = int(math.ceil(t1 * self.fs - 1e-9))
        return self.read_samples(s0, s1, idx)

    def _read(self, s0: int, s1: int, idx: list) -> np.ndarray:  # 0 <= s0 < s1 <= n_samples
        raise NotImplementedError

    # sidecar files, for annotation adapters
    @property
    def rel_dir(self) -> str:
        d = str(PurePosixPath(self.id).parent)
        return "" if d == "." else d

    def sibling_names(self) -> list:
        return self.source.dir_names(self.rel_dir)

    def read_sibling(self, name: str) -> bytes | None:
        return self.source.read_file((self.rel_dir + "/" + name) if self.rel_dir else name)

    def edf_annotations(self) -> list:
        return []

    @property
    def has_embedded_annotations(self) -> bool:
        return False


def _grid_read(edf: edfmod.EdfFile, sigs: list, factors: list, fs: float, s0: int, s1: int) -> np.ndarray:
    """Samples [s0, s1) on the base grid of several EDF signals (other rates interpolated linearly)."""
    a_list, b_list, plans = [], [], []
    for s in sigs:
        r = s.fs / fs
        if abs(r - 1.0) < 1e-12:
            a, b = s0, s1
        else:
            a = int(math.floor(s0 * r))
            b = int(math.floor((s1 - 1) * r)) + 2
        a_list.append(a)
        b_list.append(b)
        plans.append(r)
    vals = edf.read_physical([s.index for s in sigs], a_list, b_list, factors)
    out = np.empty((len(sigs), s1 - s0), np.float32)
    for j, (v, a, r, s) in enumerate(zip(vals, a_list, plans, sigs)):
        if abs(r - 1.0) < 1e-12:
            out[j] = v
            continue
        pos = np.arange(s0, s1, dtype=np.float64) * r - a
        n_native = edf.n_records * s.samples_per_record
        i0 = np.floor(pos).astype(np.int64)
        w = (pos - i0).astype(np.float32)
        i0c = np.clip(i0, 0, len(v) - 1)
        i1c = np.clip(i0 + 1, 0, len(v) - 1)
        y = v[i0c] * (1 - w) + v[i1c] * w
        y[(pos + a) > n_native - 1 + 1e-9] = np.nan
        out[j] = y
    return out


class EdfRecording(Recording):
    def __init__(self, source, rid: str, edf: edfmod.EdfFile, path: str | None = None):
        super().__init__(source, rid)
        self.edf = edf
        self.path = path
        self.fmt = edf.format_name
        h = edf.header
        self.sigs = edf.data_signals
        self.factors = []
        for s in self.sigs:
            kind = guess_kind(s.label)
            f = edfmod.uv_factor(s.dimension)
            if kind in edfmod.BIOPOTENTIAL_KINDS and f is not None:
                unit = "uV"
            elif kind in edfmod.BIOPOTENTIAL_KINDS and not s.dimension.strip():
                unit, f = "uV", 1.0
                self.notes.append(f"{s.label}: no physical dimension in the header; taken as uV")
            else:
                unit, f = s.dimension, 1.0
            self.labels.append(s.label)
            self.kinds.append(kind)
            self.units.append(unit)
            self.rates.append(s.fs)
            self.factors.append(f)
        self.fs = base_rate(self.rates, self.kinds)
        self.n_samples = int(round(edf.duration_s * self.fs)) if self.fs > 0 else 0
        self.start = h.start
        self.patient = h.patient
        rec = h.recording.split()
        self.equipment = " ".join(rec[4:5]).replace("_", " ") if rec and rec[0].lower() == "startdate" else \
            h.recording
        self.notes = list(h.notes) + self.notes
        rates = sorted({round(r, 6) for r in self.rates})
        if len(rates) > 1:
            self.notes.append("mixed sampling rates (" + ", ".join(f"{r:g}" for r in rates) + " Hz): drawn on the "
                              f"{self.fs:g} Hz grid, other channels linearly interpolated")

    def _read(self, s0, s1, idx):
        return _grid_read(self.edf, [self.sigs[i] for i in idx], [self.factors[i] for i in idx], self.fs, s0, s1)

    def edf_annotations(self) -> list:
        return self.edf.annotations() if self.edf.has_annotation_signal else []

    @property
    def has_embedded_annotations(self) -> bool:
        return self.edf.has_annotation_signal


class StoreRecording(Recording):
    fmt = "store"

    def __init__(self, source, rid: str, line: dict, arr: np.ndarray, unit_uv: float, cfg: dict):
        super().__init__(source, rid)
        self.meta = line
        self.arr = arr
        self.unit_uv = float(unit_uv)
        names = list(line.get("ch_names") or [f"ch{i}" for i in range(arr.shape[0])])
        self.labels = names
        self.kinds = [guess_kind(n) if guess_kind(n) != "other" else "eeg" for n in names]
        self.units = ["uV"] * len(names)
        self.fs = float(line.get("sfreq") or cfg.get("sfreq") or 200.0)
        self.rates = [self.fs] * len(names)
        self.n_samples = int(min(arr.shape[1], line.get("n_samples") or arr.shape[1]))
        self.path = None
        self.patient = str(line.get("subject", ""))
        bits = [f"{k}={cfg[k]}" for k in ("montage", "l_freq", "h_freq", "notch", "clip") if k in cfg]
        self.notes = ["preprocessed store" + (f" ({', '.join(bits)})" if bits else "")]
        if line.get("offset_s"):
            self.notes.append(f"starts {float(line['offset_s']):g} s into the original recording")

    def _read(self, s0, s1, idx):
        x = np.asarray(self.arr[idx, s0:s1], dtype=np.float32)
        return x * np.float32(self.unit_uv)


class ArrayRecording(Recording):
    """A recording held in memory as float32 [C, n] (HMS parquet)."""

    def __init__(self, source, rid: str, data: np.ndarray, labels: list, fs: float, fmt: str):
        super().__init__(source, rid)
        self.fmt = fmt
        self.data = data
        self.labels = list(labels)
        self.kinds = [guess_kind(lab) for lab in labels]
        self.units = ["uV" if k != "other" else "" for k in self.kinds]
        self.fs = float(fs)
        self.rates = [self.fs] * len(labels)
        self.n_samples = data.shape[1]

    def _read(self, s0, s1, idx):
        return self.data[idx, s0:s1]


# ---------------------------------------------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------------------------------------------
class DatasetSource:
    def __init__(self, entry: dict):
        self.entry = entry
        self.id = entry.get("id", "?")
        self.root = entry.get("root")
        self._items = None
        self._items_t = 0.0
        self._lock = threading.Lock()

    # listing
    def _list_items(self) -> list:
        raise NotImplementedError

    def items(self) -> list:
        with self._lock:
            if self._items is None or time.time() - self._items_t > LISTING_TTL_S:
                self._items = sorted(self._list_items(), key=lambda it: natural_key(it["id"]))
                self._items_t = time.time()
                self._ids = {it["id"] for it in self._items}
            return self._items

    def listed(self) -> bool:
        """Is a fresh in-memory listing at hand (so items() will not walk)?"""
        return self._items is not None and time.time() - self._items_t <= LISTING_TTL_S

    def invalidate(self) -> None:
        """Forget the in-memory listing so the next items() walks again."""
        with self._lock:
            self._items = None

    def all_ids(self) -> list:
        return [it["id"] for it in self.items()]

    def list(self, q=None, offset=0, limit=200) -> dict:
        return page(self.items(), q, offset, limit)

    def page_info(self, ids: list, budget_s: float = 1.0) -> dict:
        """Per-id duration_s / has_annotations that the listing left null (cheap reads only)."""
        return {}

    def open(self, rid: str) -> Recording:
        raise NotImplementedError

    def status(self) -> tuple:
        if self.root and not os.path.exists(self.root):
            return "offline", f"root {self.root} not found"
        return "ok", ""

    # files around recordings (annotation sidecars)
    def dir_names(self, rel_dir: str) -> list:
        return []

    def read_file(self, rel: str) -> bytes | None:
        return None

    def files(self) -> list:
        return []


class FolderMixin:
    """Sidecar access for datasets that are folders on disk."""

    def _abs(self, rel: str) -> str:
        return os.path.join(self.root, *safe_rel(rel).split("/")) if rel else self.root

    def dir_names(self, rel_dir: str) -> list:
        try:
            return sorted(os.listdir(self._abs(rel_dir) if rel_dir else self.root))
        except OSError:
            return []

    def read_file(self, rel: str) -> bytes | None:
        try:
            with open(self._abs(rel), "rb") as f:
                return f.read()
        except OSError:
            return None

    def files(self) -> list:
        out = []
        for d, dirs, fs in os.walk(self.root):
            dirs.sort()
            rd = os.path.relpath(d, self.root).replace(os.sep, "/")
            for f in fs:
                out.append(f if rd == "." else rd + "/" + f)
        return out


def _edf_duration(path: str) -> float | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_mtime, st.st_size)
    hit = _HEADER_CACHE.get(key)
    if hit is not None:
        return hit
    try:
        with open(path, "rb") as f:
            head = f.read(256)
            ns = int(float(head[252:256].decode("latin-1").strip() or 0))
            raw = head + f.read(256 * ns)
        h, n, _ = edfmod.parse_header(raw, st.st_size)
        d = round(n * h.record_duration, 6)
    except Exception:
        d = None
    _HEADER_CACHE.put(key, d)
    return d


class EdfSource(FolderMixin, DatasetSource):
    def __init__(self, entry: dict):
        super().__init__(entry)
        if not self.root:
            raise ServiceError(f"dataset {self.id}: no root", 400)
        self.match = Matcher(entry.get("glob"), entry.get("exclude"))
        self._open_lock = threading.Lock()

    def _list_items(self) -> list:
        if not os.path.isdir(self.root):
            raise NotFound(f"dataset {self.id}: root {self.root} not found")
        return [item(rel) for rel in walk(self.root, self.match)]

    def page_info(self, ids: list, budget_s: float = 1.0) -> dict:
        """{id: {duration_s, has_annotations}} for these ids, each opened directly (no walk), header reads within
        the time budget; ids that are not recordings of this dataset are left out."""
        out = {}
        deadline = time.time() + budget_s
        for rid in ids:
            if time.time() > deadline:
                break
            try:
                rel = safe_rel(rid)
            except BadRequest:
                continue
            if self.match(rel):
                out[rid] = {"duration_s": _edf_duration(self._abs(rel)), "has_annotations": None}
        return out

    def list(self, q=None, offset=0, limit=200) -> dict:
        res = super().list(q, offset, limit)
        deadline = time.time() + 1.0  # header reads for this page only, within a time budget
        for it in res["items"]:
            if time.time() > deadline:
                break
            it["duration_s"] = _edf_duration(self._abs(it["id"]))
        return res

    def open(self, rid: str) -> Recording:
        rel = safe_rel(rid)
        if not self.match(rel):
            raise NotFound(f"{rid}: not a recording of dataset {self.id}")
        path = self._abs(rel)
        if not os.path.isfile(path):
            raise NotFound(f"recording {rid} not found in dataset {self.id}")
        try:
            f = edfmod.EdfFile(path)
        except (ValueError, OSError) as e:
            raise ServiceError(f"{rid}: cannot read: {e}", 400)
        return EdfRecording(self, rel, f, path)


class ZipEdfSource(DatasetSource):
    def __init__(self, entry: dict):
        super().__init__(entry)
        self.match = Matcher(entry.get("glob"), entry.get("exclude"))
        self._zip = None
        self._zlock = threading.Lock()

    def _z(self) -> zipfile.ZipFile:
        if self._zip is None:
            if not self.root or not os.path.isfile(self.root):
                raise NotFound(f"dataset {self.id}: zip {self.root} not found")
            self._zip = zipfile.ZipFile(self.root)
            self._names = [n for n in self._zip.namelist() if not n.endswith("/")]
            self._name_set = set(self._names)
        return self._zip

    def files(self) -> list:
        with self._zlock:
            self._z()
            return list(self._names)

    def _list_items(self) -> list:
        return [item(n) for n in self.files() if self.match(n)]

    def member(self, name: str) -> bytes:
        key = (self.root, name)

        def load():
            with self._zlock:
                return self._z().read(name)
        return ZIP_MEMBER_CACHE.get_or_compute(key, load)

    def dir_names(self, rel_dir: str) -> list:
        pre = rel_dir + "/" if rel_dir else ""
        return sorted(n[len(pre):] for n in self.files() if n.startswith(pre) and "/" not in n[len(pre):])

    def read_file(self, rel: str) -> bytes | None:
        with self._zlock:
            self._z()
            if rel not in self._name_set:
                return None
        return self.member(rel)

    def open(self, rid: str) -> Recording:
        with self._zlock:
            self._z()
            ok = rid in self._name_set
        if not ok or not self.match(rid):
            raise NotFound(f"recording {rid} not found in dataset {self.id}")
        data = self.member(rid)
        try:
            f = edfmod.EdfFile(io.BytesIO(data))
        except ValueError as e:
            raise ServiceError(f"{rid}: cannot read: {e}", 400)
        rec = EdfRecording(self, rid, f, None)
        rec.notes.append("read from a zip archive (the member is held in memory)")
        return rec


class StoreSource(FolderMixin, DatasetSource):
    def __init__(self, entry: dict):
        super().__init__(entry)
        self._lines = None
        self._cfg = None

    def _load(self):
        if self._lines is None:
            mf = os.path.join(self.root or "", "manifest.jsonl")
            if not os.path.isfile(mf):
                raise NotFound(f"dataset {self.id}: {mf} not found")
            lines = {}
            with open(mf, "r", encoding="utf-8") as f:
                for raw in f:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        d = json.loads(raw)
                    except ValueError:
                        continue
                    if "file" in d:
                        lines[str(d["file"])] = d
            cfg = {}
            cp = os.path.join(self.root, "preprocess_config.json")
            if os.path.isfile(cp):
                with open(cp, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            self._lines, self._cfg = lines, cfg
        return self._lines, self._cfg

    def _list_items(self) -> list:
        lines, _ = self._load()
        out = []
        for k, d in lines.items():
            dur = d.get("duration_s")
            if dur is None and d.get("n_samples") and d.get("sfreq"):
                dur = d["n_samples"] / d["sfreq"]
            ann = d.get("annotations")
            out.append(item(k, float(dur) if dur is not None else None,
                            bool(ann) if ann is not None else None, group=str(d.get("subject", "")) or None))
        return out

    def open(self, rid: str) -> Recording:
        lines, cfg = self._load()
        if rid not in lines:
            raise NotFound(f"recording {rid} not found in dataset {self.id}")
        path = os.path.join(self.root, "arrays", *safe_rel(rid).split("/"))
        if not os.path.isfile(path):
            raise NotFound(f"{path} not found")
        arr = np.load(path, mmap_mode="r")
        rec = StoreRecording(self, rid, lines[rid], arr, cfg.get("unit_uv", 1.0), cfg)
        rec.path = path
        return rec

    def manifest_line(self, rid: str) -> dict | None:
        return self._load()[0].get(rid)


def _pyarrow_parquet():
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ServiceError("reading HMS parquet files needs pyarrow, which is not installed on this machine "
                           "(pip install pyarrow)", 400)
    return pq


class HmsSource(FolderMixin, DatasetSource):
    def __init__(self, entry: dict):
        super().__init__(entry)
        self._labels = None
        self._llock = threading.Lock()

    def labels(self) -> dict:
        """eeg_id -> list of train.csv rows (dicts), read once."""
        import csv
        with self._llock:
            if self._labels is None:
                rows: dict = {}
                p = os.path.join(self.root, "train.csv")
                if os.path.isfile(p):
                    with open(p, newline="", encoding="utf-8") as f:
                        for r in csv.DictReader(f):
                            rows.setdefault(str(r.get("eeg_id", "")).strip(), []).append(r)
                self._labels = rows
            return self._labels

    def _list_items(self) -> list:
        d = os.path.join(self.root, "train_eegs")
        if not os.path.isdir(d):
            raise NotFound(f"dataset {self.id}: {d} not found")
        lab = self.labels()
        out = []
        for e in os.scandir(d):
            if e.name.endswith(".parquet"):
                stem = e.name[:-8]
                rows = lab.get(stem)
                out.append(item("train_eegs/" + e.name, None, bool(rows) if lab else None,
                                group=str(rows[0].get("patient_id", "")) if rows else ""))
        return out

    def open(self, rid: str) -> Recording:
        rel = safe_rel(rid)
        path = self._abs(rel)
        if not rel.endswith(".parquet") or not os.path.isfile(path):
            raise NotFound(f"recording {rid} not found in dataset {self.id}")

        def load():
            pq = _pyarrow_parquet()
            t = pq.read_table(path)
            cols = list(t.column_names)
            x = np.stack([np.asarray(t.column(c).to_numpy(zero_copy_only=False), np.float32) for c in cols])
            return cols, x
        cols, x = PARQUET_CACHE.get_or_compute(path, load)
        rec = ArrayRecording(self, rel, x, cols, float(self.entry.get("fs", 200.0)), "parquet")
        rec.path = path
        rec.notes.append("HMS parquet: the file is read whole (it is small); values taken as microvolts at "
                         f"{rec.fs:g} Hz")
        return rec


def make_source(entry: dict) -> DatasetSource:
    fmt = entry.get("format", "edf")
    if fmt == "edf":
        return EdfSource(entry)
    if fmt == "zip-edf":
        return ZipEdfSource(entry)
    if fmt == "store":
        return StoreSource(entry)
    if fmt == "hms":
        return HmsSource(entry)
    if fmt == "synthetic":
        from .synthetic import SyntheticSource
        return SyntheticSource(entry)
    raise BadRequest(f"dataset {entry.get('id')}: unknown format {fmt!r} (choose from {', '.join(FORMATS)})")
