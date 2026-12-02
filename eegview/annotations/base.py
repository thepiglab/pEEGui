"""Shared pieces of the annotation adapters: the adapter registry, Track construction, small parsers."""

from __future__ import annotations

import re

ADAPTERS: dict = {}


def adapter(name: str):
    """Register `load(entry, rec) -> list[Track]` under `name` (the value used in a dataset's `annotations`)."""
    def deco(fn):
        ADAPTERS[name] = fn
        return fn
    return deco


def track(tid: str, name: str, kind: str, items: list, labels: list | None = None, source: str = "") -> dict:
    """A Track (API.md): items sorted by t0, t1 >= t0, labels in first-seen order unless given."""
    clean = []
    for it in items:
        t0 = float(it["t0"])
        t1 = float(it.get("t1", t0))
        d = {"t0": round(t0, 6), "t1": round(max(t0, t1), 6), "label": str(it.get("label", ""))}
        for k, v in it.items():
            if k not in ("t0", "t1", "label") and v is not None and v != "":
                d[k] = v
        clean.append(d)
    clean.sort(key=lambda d: (d["t0"], d["t1"]))
    if labels is None:
        labels = []
        for d in clean:
            if d["label"] not in labels:
                labels.append(d["label"])
    else:
        labels = list(labels)
        for d in clean:
            if d["label"] not in labels:
                labels.append(d["label"])
    return {"id": tid, "name": name, "kind": kind, "source": source, "labels": labels, "items": clean}


def text(b: bytes | None) -> str:
    if b is None:
        return ""
    try:
        return b.decode("utf-8-sig")
    except UnicodeDecodeError:
        return b.decode("latin-1")


def clock(s: str | None) -> float | None:
    """'19.58.36', '19:58:36', ' 02.38.37 ' -> seconds after midnight."""
    if not s:
        return None
    m = re.search(r"(\d{1,2})[.:](\d{2})[.:](\d{2})", s)
    return None if not m else int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])


def start_clock(rec) -> float | None:
    """Seconds after midnight of the recording's start, from its ISO start time."""
    if not getattr(rec, "start", None):
        return None
    return clock(rec.start.split("T", 1)[-1])


def stem(rec) -> str:
    name = rec.id.rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[0] if "." in name else name


def basename(rec) -> str:
    return rec.id.rsplit("/", 1)[-1]
