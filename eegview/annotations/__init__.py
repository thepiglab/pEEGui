"""Annotation adapters, one per source, behind one interface: `load(entry, rec) -> list[Track]`.

A dataset's `annotations = [...]` names the adapters that apply; their tracks are concatenated. EDF+ annotations
embedded in the recording are always read for EDF+ files.
"""

from __future__ import annotations

from . import clinical, embedded, generic, seizures, sleep, tuh  # noqa: F401  (register the adapters)
from .base import ADAPTERS, track

NAMES = sorted(ADAPTERS)


def load(entry: dict, rec) -> dict:
    """{"tracks": [...], "notes": [...]} for one recording."""
    wanted = list(entry.get("annotations") or [])
    if rec.has_embedded_annotations and "edf+" not in wanted:
        wanted.insert(0, "edf+")
    tracks, notes = [], []
    for name in wanted:
        fn = ADAPTERS.get(name)
        if fn is None:
            notes.append(f"unknown annotation source {name!r}")
            continue
        try:
            got = fn(entry, rec) or []
        except Exception as e:  # a malformed sidecar must not break the recording
            notes.append(f"{name}: could not read annotations ({type(e).__name__}: {e})")
            continue
        for t in got:
            t = dict(t)
            t.setdefault("source", name)
            tracks.append(t)
    seen: dict = {}
    for t in tracks:  # unique ids
        base = t["id"]
        n = seen.get(base, 0)
        if n:
            t["id"] = f"{base}-{n + 1}"
        seen[base] = n + 1
    return {"tracks": tracks, "notes": notes}


__all__ = ["ADAPTERS", "NAMES", "load", "track"]
