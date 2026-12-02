"""Annotations stored with the signals: EDF+ TALs and a preprocessed store's manifest."""

from __future__ import annotations

from .base import adapter, track
from .sleep import SLEEP_EDF, STAGES, merge_stages


@adapter("edf+")
def edf_plus(entry: dict, rec) -> list:
    """The recording's own EDF+/BDF+ annotations (always on for EDF+ files): an events track, and a sleep-stage
    track when the file scores its epochs with the usual "Sleep stage W/1/2/3/4/R" labels (as Sleep-EDF and MNE
    write them)."""
    anns = rec.edf_annotations()
    if not anns:
        return []
    items, stages = [], []
    for a in anns:
        it = {"t0": a.onset, "t1": a.onset + a.duration, "label": a.text}
        if a.channel:
            it["channel"] = a.channel
        st = SLEEP_EDF.get(a.text.strip().lower())
        (stages if st is not None and a.duration > 0 and not a.channel else items).append((it, st))
    items = [it for it, _ in items]
    out = []
    if len(stages) >= 2:
        sl = [dict(it, label=st) for it, st in stages]
        labels = STAGES + (["?"] if any(s["label"] == "?" for s in sl) else [])
        out.append(track("stages", "Sleep stage", "stages", merge_stages(sl), labels, source="EDF+ annotations"))
    else:   # a single stage label is an ordinary event
        items += [it for it, _ in stages]
        items.sort(key=lambda d: d["t0"])
    if items:
        out.append(track("edf-annotations", "Annotations", "events", items, source="EDF+ annotations"))
    return out


@adapter("manifest")
def manifest(entry: dict, rec) -> list:
    """The `annotations` list of a store's manifest line: dicts {onset, duration, description} or [onset,
    duration, text] triples, in seconds from the original file's
    start; the store may start `offset_s` into that file."""
    line = getattr(rec, "meta", None) or {}
    anns = line.get("annotations") or []
    off = float(line.get("offset_s") or 0.0)
    items = []
    for a in anns:
        if isinstance(a, dict):
            on = a.get("onset")
            du = a.get("duration", 0.0)
            tx = a.get("description", a.get("text", a.get("label", "")))
        elif isinstance(a, (list, tuple)) and len(a) >= 3:
            on, du, tx = a[0], a[1], a[2]
        else:
            continue
        try:
            on, du = float(on) - off, float(du or 0.0)
        except (TypeError, ValueError):
            continue
        tx = str(tx).strip()
        if not tx or on + du < 0 or on > rec.duration_s:
            continue
        items.append({"t0": max(0.0, on), "t1": on + du, "label": tx})
    if not items:
        return []
    return [track("manifest", "Annotations (manifest)", "events", items, source="manifest.jsonl")]
