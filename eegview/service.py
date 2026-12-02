"""Service.handle(op, dataset_entry, args) -> (result, payload): the one entry point that the local HTTP server (for
datasets on this machine) and the remote worker both call. Ops: ping, recordings, listing, page_info, recording, tile,
annotations, raw, measures, trends.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import warnings
import zlib

import numpy as np

from . import dsp, montage, qeeg, tiles
from .annotations import load as load_annotations
from .cache import LRU
from .errors import BadRequest, ServiceError
from .sources import make_source, pack_items

MAX_RAW_VALUES = 1 << 26
SCALE_STRETCHES = 6
SCALE_STRETCH_S = 10.0


def dataset_key(entry: dict) -> str:
    return hashlib.sha1(json.dumps(entry, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _num(args: dict, key: str, default=None, kind=float):
    v = args.get(key, default)
    if v is None or v == "":
        if default is None:
            raise BadRequest(f"missing argument {key!r}")
        return default
    try:
        x = kind(float(v)) if kind is int else kind(v)
    except (TypeError, ValueError):
        raise BadRequest(f"argument {key!r} must be a number, not {v!r}")
    if isinstance(x, float) and not math.isfinite(x):
        raise BadRequest(f"argument {key!r} must be finite")
    return x


def _sig(x: float, digits: int = 3) -> float:
    if not x or not math.isfinite(x):
        return 0.0
    return float(f"{x:.{digits}g}")


class Service:
    def __init__(self, tile_cache_bytes: int = 256 << 20):
        self.sources = LRU(max_items=64)
        self.recs = LRU(max_items=32)
        self.rec_json = LRU(max_items=256)
        self.montages = LRU(max_items=64)
        self.anns = LRU(max_items=256)
        self.tiles = LRU(max_bytes=tile_cache_bytes)
        self.qeeg = LRU(max_items=256)

    # -- plumbing --
    def source(self, entry: dict):
        return self.sources.get_or_compute(dataset_key(entry), lambda: make_source(entry))

    def recording(self, entry: dict, rid):
        if not isinstance(rid, str) or not rid:
            raise BadRequest("missing argument 'rec'")
        src = self.source(entry)
        return self.recs.get_or_compute((dataset_key(entry), rid), lambda: src.open(rid))

    def montage_set(self, entry: dict, rec) -> dict:
        def build():
            return {m.id: m for m in montage.build_all(rec.labels, rec.kinds, rec.units)}
        return self.montages.get_or_compute((dataset_key(entry), rec.id), build)

    # -- ops --
    def handle(self, op: str, entry: dict, args: dict | None = None) -> tuple:
        args = args or {}
        fn = getattr(self, "op_" + str(op), None)
        if fn is None:
            raise BadRequest(f"unknown op {op!r}")
        return fn(entry or {}, args)

    def op_ping(self, entry, args):
        try:
            import pyarrow  # noqa: F401
            pa = True
        except ImportError:
            pa = False
        return {"pong": True, "python": sys.version.split()[0], "numpy": np.__version__, "pyarrow": pa,
                "pid": os.getpid()}, b""

    def op_recordings(self, entry, args):
        src = self.source(entry)
        return src.list(args.get("q") or None, _num(args, "offset", 0, int), _num(args, "limit", 200, int)), b""

    def op_listing(self, entry, args):
        """The complete sorted listing as one payload: zlib-compressed JSON {"version": 1, "items": [[id, group,
        duration_s, has_annotations], ...]} (group null when it is the id's parent folder)."""
        t = time.time()
        src = self.source(entry)
        if args.get("refresh"):
            src.invalidate()
        items = src.items()
        body = zlib.compress(json.dumps({"version": 1, "items": pack_items(items)},
                                        separators=(",", ":")).encode("utf-8"), 6)
        return {"total": len(items), "elapsed_s": round(time.time() - t, 3), "encoding": "zlib-json"}, body

    def op_page_info(self, entry, args):
        """{"items": {id: {"duration_s", "has_annotations"}}} for the ids given (a page of a cached listing),
        opening each directly by id within a 1 s budget of header reads."""
        ids = args.get("ids") or []
        if isinstance(ids, str):
            ids = [i for i in ids.split(",") if i]
        if not isinstance(ids, list) or len(ids) > 5000:
            raise BadRequest("ids must be a list of at most 5000 recording ids")
        return {"items": self.source(entry).page_info([str(i) for i in ids])}, b""

    def op_recording(self, entry, args):
        rid = args.get("rec")
        key = (dataset_key(entry), rid)
        return self.rec_json.get_or_compute(key, lambda: self._describe(entry, self.recording(entry, rid))), b""

    def _describe(self, entry, rec) -> dict:
        ms = self.montage_set(entry, rec)
        scales = self._scales(rec, ms)
        plan = qeeg.Plan(rec, ms["avg"])
        out = []
        for mid in montage.MONTAGES:
            m = ms[mid]
            d = m.describe()
            for c, s in zip(d["channels"], scales.get(mid, [])):
                c["scale"] = s
            out.append(d)
        return {"id": rec.id, "name": rec.name, "duration_s": round(rec.duration_s, 6), "start": rec.start,
                "fs": rec.fs, "info": rec.info(), "montages": out, "default_montage": self._default_montage(entry, ms),
                "tile_bins": tiles.TILE_BINS, "max_level": tiles.max_level(rec.n_samples),
                "n_samples": rec.n_samples,
                "line_freq": (entry.get("line_freq_by_rec") or {}).get(rec.id, entry.get("line_freq")),
                "measures": {"available": plan.available, "why": plan.why, "electrodes": len(plan.names)}}

    @staticmethod
    def _default_montage(entry: dict, ms: dict) -> str:
        """The registry's `montage` when this recording can form it, else "raw"."""
        want = entry.get("montage")
        return want if want in ms and ms[want].available else "raw"

    def _scales_impl(self, rec, ms: dict) -> dict:
        """Robust amplitude per montage channel: 95th percentile of |x - median| over a few sampled stretches
        (0.5 Hz high-passed for biopotential channels)."""
        n = rec.n_samples
        if n == 0 or not rec.labels:
            return {}
        L = int(min(n, SCALE_STRETCH_S * rec.fs))
        k = SCALE_STRETCHES if n > L * SCALE_STRETCHES else max(1, n // max(1, L))
        starts = sorted({int(round(i * (n - L) / max(1, k - 1))) if k > 1 else 0 for i in range(k)})
        stretches = [rec.read_samples(s, s + L) for s in starts]
        out = {}
        for mid, m in ms.items():
            if not m.available or not m.channels:
                continue
            bio = np.array([c["kind"] != "other" for c in m.channels])
            parts = []
            for x in stretches:
                y = montage.apply(m.matrix, x)
                if bio.any() and L >= 8:
                    y[bio] = dsp.filter_array(y[bio], rec.fs, hp=0.5)
                parts.append(y - np.nanmedian(y, axis=1, keepdims=True) if np.isfinite(y).any() else y)
            z = np.concatenate(parts, axis=1)
            out[mid] = [_sig(v) for v in dsp.robust_scale(z)]
        return out

    def _scales(self, rec, ms: dict) -> dict:
        with warnings.catch_warnings():  # all-NaN stretches (HMS) are expected
            warnings.simplefilter("ignore", RuntimeWarning)
            return self._scales_impl(rec, ms)

    def op_tile(self, entry, args):
        rec = self.recording(entry, args.get("rec"))
        mid = args.get("montage") or "raw"
        ms = self.montage_set(entry, rec)
        if mid not in ms:
            raise BadRequest(f"unknown montage {mid!r} (choose from {', '.join(montage.MONTAGES)})")
        m = ms[mid]
        if not m.available:
            raise BadRequest(f"montage {mid} is not available for this recording: {m.why}")
        level = _num(args, "level", 0, int)
        index = _num(args, "index", 0, int)
        ml = tiles.max_level(rec.n_samples)
        if level < 0 or level > ml:
            raise BadRequest(f"level must be between 0 and {ml}")
        if index < 0:
            raise BadRequest("index must be >= 0")
        hp, lp, notch = dsp.active(rec.fs, _num(args, "hp", 0.0), _num(args, "lp", 0.0), _num(args, "notch", 0.0))
        key = (dataset_key(entry), rec.id, mid, hp, lp, notch, level, index)

        def compute():
            h, data = tiles.compute(rec, m, level, index, hp, lp, notch)
            return h, tiles.encode(h, data)
        header, body = self.tiles.get_or_compute(key, compute)
        if args.get("wire") == tiles.WIRE:  # asked for by the local server when this runs as a remote worker
            return dict(header, wire=tiles.WIRE), tiles.pack_wire(body)
        return dict(header), body

    def op_annotations(self, entry, args):
        rec = self.recording(entry, args.get("rec"))
        return self.anns.get_or_compute((dataset_key(entry), rec.id), lambda: load_annotations(entry, rec)), b""

    def op_raw(self, entry, args):
        """float32 [channels, samples] of as-recorded channels over [t0, t1) clipped to the recording.
        args: rec, t0, t1, and `channels` (labels) or `kinds` (default ["eeg"])."""
        rec = self.recording(entry, args.get("rec"))
        t0 = max(0.0, _num(args, "t0", 0.0))
        t1 = min(rec.duration_s, _num(args, "t1", rec.duration_s))
        names = args.get("channels")
        if names:
            if isinstance(names, str):
                names = [n for n in names.split(",") if n]
            idx = []
            for nm in names:
                if nm not in rec.labels:
                    raise BadRequest(f"no channel {nm!r} in this recording")
                idx.append(rec.labels.index(nm))
        else:
            kinds = args.get("kinds") or ["eeg"]
            if isinstance(kinds, str):
                kinds = kinds.split(",")
            idx = [i for i, k in enumerate(rec.kinds) if k in kinds]
        s0 = int(math.ceil(t0 * rec.fs - 1e-9))
        s1 = max(s0, int(math.ceil(t1 * rec.fs - 1e-9)))
        if len(idx) * (s1 - s0) > MAX_RAW_VALUES:
            raise BadRequest("requested span is too large")
        x = rec.read_samples(s0, s1, idx) if idx else np.zeros((0, s1 - s0), np.float32)
        res = {"names": [rec.labels[i] for i in idx], "kinds": [rec.kinds[i] for i in idx],
               "units": [rec.units[i] for i in idx], "fs": rec.fs, "t0": s0 / rec.fs, "n": int(s1 - s0),
               "channels": len(idx), "duration_s": rec.duration_s}
        return res, np.ascontiguousarray(x, "<f4").tobytes()

    def op_measures(self, entry, args):
        """Quantitative EEG over the span [t0, t1) s on the average reference (qeeg.measures, API.md)."""
        rec = self.recording(entry, args.get("rec"))
        t0 = _num(args, "t0", 0.0)
        t1 = _num(args, "t1", rec.duration_s)
        key = (dataset_key(entry), rec.id, "measures", round(t0, 6), round(t1, 6))
        m = self.montage_set(entry, rec)["avg"]
        return self.qeeg.get_or_compute(key, lambda: qeeg.measures(rec, m, t0, t1)), b""

    def op_trends(self, entry, args):
        """Per-epoch quantitative EEG for epochs [e0, e1) of `epoch` s (qeeg.trends, API.md)."""
        rec = self.recording(entry, args.get("rec"))
        epoch = _num(args, "epoch", qeeg.EPOCH_S)
        lo, hi = qeeg.EPOCH_RANGE_S
        if not lo <= epoch <= hi:
            raise BadRequest(f"epoch must be between {lo:g} and {hi:g} s")
        m = self.montage_set(entry, rec)["avg"]
        el, n_ep = qeeg.epoch_count(rec, epoch)
        e0 = _num(args, "e0", 0, int)
        e1 = _num(args, "e1", n_ep, int)
        if e0 < 0 or e1 > n_ep or e1 <= e0:
            raise BadRequest(f"epochs must satisfy 0 <= e0 < e1 <= {n_ep} (n_epochs)")
        plan = qeeg.Plan(rec, m)
        if plan.available:
            most = qeeg.max_epochs(plan, el)
            if e1 - e0 > most:
                raise BadRequest(f"at most {most} epochs of {epoch:g} s per request (at most {qeeg.MAX_EPOCHS} "
                                 f"epochs and 2^26 sample values read); ask for chunks e0..e1")
        key = (dataset_key(entry), rec.id, "trends", epoch, e0, e1)
        return self.qeeg.get_or_compute(key, lambda: qeeg.trends(rec, m, epoch, e0, e1)), b""


def raw_array(result: dict, payload: bytes) -> np.ndarray:
    """The [channels, n] float32 array of a raw reply."""
    return np.frombuffer(payload, "<f4").reshape(result["channels"], result["n"])


__all__ = ["Service", "ServiceError", "dataset_key", "raw_array"]
