"""Clinical event files: NMT-Events per-recording CSVs. (The TUH corpora are in tuh.py.)"""

from __future__ import annotations

import csv
import io
import re
import threading

from ..montage import normalize_name
from .base import adapter, start_clock, stem, text, track

# ---- NMT-Events ----

def parse_clock_ms(s: str | None) -> float | None:
    """'13:11:36:739' (hh:mm:ss:ms), '13:11:36.739', '13:11:36' or '13.11.36' -> seconds after midnight."""
    if not s:
        return None
    m = re.fullmatch(r"\s*(\d{1,2})[:.](\d{1,2})[:.](\d{1,2})(?:([:.])(\d+))?\s*", s)
    if not m:
        return None
    t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
    if m[5]:
        t += int(m[5]) / 1000.0 if m[4] == ":" else float("0." + m[5])
    return float(t)


def group_comment(comment: str) -> str:
    c = re.sub(r"\s+", " ", (comment or "").strip().lower())
    if "poly" in c and "spike" in c:
        return "polyspike"
    if "spike" in c:
        return "spike_wave" if "wave" in c or "sw" in c.split() else "spike"
    if "sharp" in c:
        return "sharp_wave"
    if "slow" in c:
        return "slow_wave"
    return re.sub(r"[^a-z0-9]+", "_", c).strip("_") or "unspecified"


def electrodes(s: str) -> list:
    return [normalize_name(t) for t in re.split(r"[\s,;/\-]+", s or "") if t.strip()]


def _num(s: str) -> str | None:
    return str(int(s)) if s.isdigit() else None


def _rules():
    yield "exact", lambda s: s
    yield "no_leading_zeros", _num
    for k in (1, 2, 3):
        yield f"drop_{k}_trailing", (lambda k: lambda s: _num(s[:-k]) if len(s) > k else None)(k)


def map_csv_to_edf(csv_ids: list, edf_stems: list) -> dict:
    """{csv id: EDF stem} under the rule that gives the most csvs exactly one EDF (as tasks_nmt_events)."""
    csv_key = {c: _num(c) or c for c in csv_ids}
    best = None
    for _name, fn in _rules():
        index: dict = {}
        for s in edf_stems:
            k = fn(s)
            if k is not None:
                index.setdefault(k, []).append(s)
        cand = {c: sorted(index.get(csv_key[c], [])) for c in csv_ids}
        score = sum(len(v) == 1 for v in cand.values())
        if best is None or score > best[0]:
            best = (score, cand)
    return {c: v[0] for c, v in (best[1] if best else {}).items() if len(v) == 1}


_NMT: dict = {}
_NMT_LOCK = threading.Lock()


def _nmt_index(rec) -> dict:
    """EDF stem -> csv member, built once per dataset."""
    src = rec.source
    key = (src.id, src.root)
    with _NMT_LOCK:
        if key in _NMT:
            return _NMT[key]
    csvs = [f for f in src.files() if f.lower().endswith(".csv") and "csv" in f.lower().rsplit("/", 1)[0]]
    by_id = {f.rsplit("/", 1)[-1][:-4]: f for f in csvs}
    stems = sorted({i.rsplit("/", 1)[-1].rsplit(".", 1)[0] for i in src.all_ids()})
    m = map_csv_to_edf(sorted(by_id), stems)
    idx = {edf: by_id[c] for c, edf in m.items()}
    with _NMT_LOCK:
        _NMT[key] = idx
    return idx


@adapter("nmt-events")
def nmt_events(entry: dict, rec) -> list:
    member = _nmt_index(rec).get(stem(rec))
    if member is None:
        return []
    rows = list(csv.DictReader(io.StringIO(text(rec.source.read_file(member)))))
    rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in rows]
    rows = [r for r in rows if r.get("Start time")]
    first = next((r for r in rows if r.get("File Start")), {})
    t0 = parse_clock_ms(first.get("File Start"))
    if t0 is None:
        t0 = start_clock(rec)
    items = []
    for r in rows:
        a, b = parse_clock_ms(r.get("Start time")), parse_clock_ms(r.get("End time"))
        if a is None or t0 is None:
            continue
        a = (a - t0) % 86400.0
        b = a if b is None else a + ((b - t0) % 86400.0 - a) % 86400.0
        if b - a > 600.0 or a >= rec.duration_s:
            continue
        el = electrodes(r.get("Channel names", ""))
        it = {"t0": a, "t1": min(b, rec.duration_s), "label": group_comment(r.get("Comment", "")),
              "text": r.get("Comment", "")}
        if el:
            it["channel"] = el[0]
            it["channels"] = el
        items.append(it)
    return [track("nmt-events", "Events", "events", items, source=member.rsplit("/", 1)[-1])]

