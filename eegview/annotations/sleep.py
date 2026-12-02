"""Sleep scoring: HMC (<stem>_sleepscoring.txt) and Sleep-EDF (sibling *-Hypnogram.edf)."""

from __future__ import annotations

import csv
import io

from .base import adapter, stem, text, track

STAGES = ["W", "R", "N1", "N2", "N3"]


def merge_stages(items: list) -> list:
    """Join consecutive epochs of the same stage into one item."""
    out = []
    for it in sorted(items, key=lambda d: d["t0"]):
        if out and out[-1]["label"] == it["label"] and abs(out[-1]["t1"] - it["t0"]) < 1e-6:
            out[-1]["t1"] = it["t1"]
        else:
            out.append(dict(it))
    return out


@adapter("hmc")
def hmc(entry: dict, rec) -> list:
    name = stem(rec) + "_sleepscoring.txt"
    raw = rec.read_sibling(name)
    if raw is None:
        return []
    rows = list(csv.reader(io.StringIO(text(raw))))
    if not rows:
        return []
    head = [h.strip().lower() for h in rows[0]]

    def col(key, default):
        return head.index(key) if key in head else default
    i_on, i_du, i_an, i_ch = col("recording onset", 2), col("duration", 3), col("annotation", 4), \
        col("linked channel", 5)
    stages, events = [], []
    for r in rows[1:]:
        if len(r) <= max(i_on, i_an):
            continue
        try:
            on = float(r[i_on])
            du = float(r[i_du]) if i_du < len(r) and r[i_du].strip() else 0.0
        except ValueError:
            continue
        ann = r[i_an].strip()
        if ann.lower().startswith("sleep stage"):
            st = ann.split()[-1].upper()
            st = {"REM": "R", "WAKE": "W"}.get(st, st)
            stages.append({"t0": on, "t1": on + (du or 30.0), "label": st if st in STAGES else "?"})
        elif ann:
            it = {"t0": on, "t1": on + du, "label": ann}
            ch = r[i_ch].strip() if i_ch < len(r) else ""
            if ch:
                it["channel"] = ch
            events.append(it)
    out = []
    if stages:
        labels = STAGES + (["?"] if any(s["label"] == "?" for s in stages) else [])
        out.append(track("stages", "Sleep stage", "stages", merge_stages(stages), labels, source=name))
    if events:
        out.append(track("events", "Events", "events", events, source=name))
    return out


SLEEP_EDF = {"sleep stage w": "W", "sleep stage 1": "N1", "sleep stage 2": "N2", "sleep stage 3": "N3",
             "sleep stage 4": "N3", "sleep stage r": "R", "sleep stage ?": "?", "movement time": "?",
             # AASM labels, as HMC's EDF+ scoring files write them
             "sleep stage n1": "N1", "sleep stage n2": "N2", "sleep stage n3": "N3"}


@adapter("sleep-edf")
def sleep_edf(entry: dict, rec) -> list:
    """For XXXXXXE0-PSG.edf the hypnogram is the sibling starting with the same 6 characters and ending
    -Hypnogram.edf (an EDF+ file of 'Sleep stage W|1|2|3|4|R|?' and 'Movement time' with durations)."""
    from ..edf import EdfFile

    name = rec.id.rsplit("/", 1)[-1]
    cands = sorted(n for n in rec.sibling_names() if n[:6].lower() == name[:6].lower()
                   and n.lower().endswith("-hypnogram.edf"))
    if not cands:
        return []
    hyp = cands[0]
    raw = rec.read_sibling(hyp)
    if raw is None:
        return []
    f = EdfFile(io.BytesIO(raw))
    shift = 0.0
    if f.header.start and rec.start and f.header.start != rec.start:
        from datetime import datetime
        try:
            shift = (datetime.fromisoformat(f.header.start) - datetime.fromisoformat(rec.start)).total_seconds()
        except ValueError:
            shift = 0.0
    items = []
    for a in f.annotations():
        lab = SLEEP_EDF.get(a.text.strip().lower())
        if lab is None:
            continue
        items.append({"t0": a.onset + shift, "t1": a.onset + shift + a.duration, "label": lab})
    if not items:
        return []
    labels = STAGES + (["?"] if any(s["label"] == "?" for s in items) else [])
    return [track("stages", "Sleep stage", "stages", merge_stages(items), labels, source=hyp)]
