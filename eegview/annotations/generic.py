"""Generic sidecars (BIDS events.tsv, <stem>.annotations.csv) and the synthetic dataset's tracks."""

from __future__ import annotations

import csv
import io
import re

from .base import adapter, stem, text, track


def _float(v, default=None):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if f == f else default


@adapter("bids")
def bids(entry: dict, rec) -> list:
    """Sibling <prefix>_events.tsv of <prefix>_<suffix>.<ext> (columns onset, duration and trial_type, eventType
    or value)."""
    s = stem(rec)
    prefix = s.rsplit("_", 1)[0] if "_" in s else s
    names = rec.sibling_names()
    cand = [prefix + "_events.tsv", s + "_events.tsv"]
    name = next((c for c in cand if c in names), None)
    if name is None:
        return []
    rows = list(csv.DictReader(io.StringIO(text(rec.read_sibling(name))), delimiter="\t"))
    items = []
    for r in rows:
        on = _float(r.get("onset"))
        if on is None:
            continue
        du = _float(r.get("duration"), 0.0) or 0.0
        lab = next((r[k] for k in ("trial_type", "eventType", "value", "event_type") if r.get(k) not in (None, "",
                                                                                                         "n/a")), "")
        items.append({"t0": on, "t1": on + max(0.0, du), "label": str(lab).strip() or "event"})
    if not items:
        return []
    kind = "intervals" if all(it["t1"] > it["t0"] for it in items) else "events"
    return [track("bids-events", "Events", kind, items, source=name)]


@adapter("csv")
def generic_csv(entry: dict, rec) -> list:
    """<stem>.annotations.csv: onset,duration,label[,channel][,track]; one track per `track` value."""
    name = stem(rec) + ".annotations.csv"
    raw = rec.read_sibling(name)
    if raw is None:
        return []
    groups: dict = {}
    for r in csv.DictReader(io.StringIO(text(raw))):
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
        on = _float(r.get("onset"))
        if on is None:
            continue
        du = _float(r.get("duration"), 0.0) or 0.0
        it = {"t0": on, "t1": on + max(0.0, du), "label": r.get("label", "")}
        if r.get("channel"):
            it["channel"] = r["channel"]
        groups.setdefault(r.get("track") or "Annotations", []).append(it)
    out = []
    for tname, items in groups.items():
        kind = "intervals" if all(it["t1"] > it["t0"] and "channel" not in it for it in items) else "events"
        tid = "csv-" + (re.sub(r"[^a-z0-9]+", "-", tname.lower()).strip("-") or "track")
        out.append(track(tid, tname, kind, items, source=name))
    return out


@adapter("synthetic")
def synthetic(entry: dict, rec) -> list:
    fn = getattr(rec, "tracks", None)
    return fn() if fn else []
