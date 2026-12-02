"""Seizure and expert-vote annotation files: CHB-MIT, Siena, Helsinki neonatal, HMS (Kaggle).

Parsing rules follow each corpus's documented file formats; numpy only, since this runs on the remote worker too.
"""

from __future__ import annotations

import csv
import io
import re
import threading

from .base import adapter, basename, clock, start_clock, stem, text, track

_CACHE: dict = {}
_LOCK = threading.Lock()


def _cached(key, fn):
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
    v = fn()
    with _LOCK:
        if len(_CACHE) > 256:
            _CACHE.clear()
        _CACHE[key] = v
    return v


def parse_chbmit_summary(s: str) -> dict:
    """{file name: [(start, end), ...]} from a chbNN-summary.txt."""
    files: dict = {}
    cur = None
    for line in s.splitlines():
        line = line.strip()
        if line.startswith("File Name:"):
            cur = line.split(":", 1)[1].strip()
            files[cur] = []
        elif cur and re.match(r"Seizure( \d+)? Start Time:", line):
            nums = re.findall(r"\d+(?:\.\d+)?", line.split(":", 1)[1])
            if nums:
                files[cur].append([float(nums[0]), None])
        elif cur and re.match(r"Seizure( \d+)? End Time:", line):
            nums = re.findall(r"\d+(?:\.\d+)?", line.split(":", 1)[1])
            if nums and files[cur]:
                files[cur][-1][1] = float(nums[0])
    return {k: [(a, b) for a, b in v if b is not None] for k, v in files.items()}


@adapter("chbmit")
def chbmit(entry: dict, rec) -> list:
    names = [n for n in rec.sibling_names() if n.lower().endswith("-summary.txt")]
    if not names:
        return []
    src = names[0]
    table = _cached(("chbmit", entry.get("root"), rec.rel_dir, src),
                    lambda: parse_chbmit_summary(text(rec.read_sibling(src))))
    fname = basename(rec)
    if fname not in table:
        return []
    items = [{"t0": a, "t1": b, "label": "seizure"} for a, b in table[fname]]
    return [track("seizures", "Seizures", "intervals", items, ["seizure"], source=src)]


def parse_siena_list(s: str) -> dict:
    """{file name: {"registration": clock s or None, "events": [("s"|"e", clock s)]}} from a Seizures-list file.
    'Start time' / 'Seizure start time' variants and stray spaces are tolerated."""
    out: dict = {}
    cur = None
    for line in s.splitlines():
        low = line.lower().strip()
        if low.startswith("file name:") or low.startswith("file name :"):
            cur = line.split(":", 1)[1].strip()
            out.setdefault(cur, {"registration": None, "events": []})
        elif cur and "registration" in low and "start" in low:
            if out[cur]["registration"] is None:
                out[cur]["registration"] = clock(line.split(":", 1)[1] if ":" in line else line)
        elif cur and "registration" not in low and ("start time" in low or "end time" in low):
            out[cur]["events"].append(("s" if "start time" in low else "e",
                                       clock(line.split(":", 1)[1] if ":" in line else line)))
    return out


@adapter("siena")
def siena(entry: dict, rec) -> list:
    sib = rec.sibling_names()
    names = [n for n in sib if n.lower().startswith("seizures-list") and n.lower().endswith(".txt")]
    if not names:
        return []
    src = names[0]
    table = _cached(("siena", entry.get("root"), rec.rel_dir, src),
                    lambda: parse_siena_list(text(rec.read_sibling(src))))
    fname = basename(rec)
    blocks = [v for k, v in table.items() if k.strip().lower() == fname.lower()]
    if not blocks:
        edfs = [n for n in sib if n.lower().endswith(".edf")]
        listed = {k.strip().lower() for k in table}
        if len(edfs) == 1 and not (listed & {e.lower() for e in edfs}):
            blocks = list(table.values())  # the lists of PN01 and PN11 misname their one file
    if not blocks:
        return []
    items = []
    for b in blocks:
        t0 = b["registration"] if b["registration"] is not None else start_clock(rec)
        if t0 is None:
            continue
        ev = b["events"]
        for (k1, a), (k2, e) in zip(ev[::2], ev[1::2]):
            if k1 != "s" or k2 != "e" or a is None or e is None:
                continue
            a, e = (a - t0) % 86400, (e - t0) % 86400
            if e < a:
                e += 86400
            if 0 < e - a <= 600 and a <= rec.duration_s + 1:  # longer ones are typos in the lists
                items.append({"t0": a, "t1": e, "label": "seizure"})
    seen, uniq = set(), []
    for it in items:
        k = (it["t0"], it["t1"])
        if k not in seen:
            seen.add(k)
            uniq.append(it)
    return [track("seizures", "Seizures", "intervals", uniq, ["seizure"], source=src)]


def _helsinki_tables(rec) -> list:
    root_names = rec.source.dir_names("")
    out = []
    for who, cands in (("A", ("annotations_2017_A_fixed.csv", "annotations_2017_A.csv")),
                       ("B", ("annotations_2017_B.csv",)), ("C", ("annotations_2017_C.csv",))):
        name = next((c for c in cands if c in root_names), None)
        if name is None:
            continue

        def parse(name=name):
            rows = list(csv.reader(io.StringIO(text(rec.source.read_file(name)))))
            if not rows:
                return {}
            head = [h.strip() for h in rows[0]]
            cols: dict = {}
            for j, h in enumerate(head):
                try:
                    n = int(float(h))
                except ValueError:
                    continue
                vals = []
                for r in rows[1:]:
                    v = r[j].strip() if j < len(r) else ""
                    try:
                        vals.append(float(v) if v else None)
                    except ValueError:
                        vals.append(None)
                while vals and vals[-1] is None:
                    vals.pop()
                cols[n] = vals
            return cols
        out.append((who, name, _cached(("helsinki", rec.source.root, name), parse)))
    return out


def _runs(flags: list) -> list:
    out, k = [], 0
    while k < len(flags):
        if flags[k]:
            e = k
            while e < len(flags) and flags[e]:
                e += 1
            out.append((float(k), float(e)))
            k = e
        else:
            k += 1
    return out


@adapter("helsinki")
def helsinki(entry: dict, rec) -> list:
    m = re.fullmatch(r"eeg(\d+)", stem(rec), re.IGNORECASE)
    if not m:
        return []
    n = int(m.group(1))
    tables = _helsinki_tables(rec)
    tracks, cols = [], []
    for who, name, tab in tables:
        col = tab.get(n)
        if col is None:
            continue
        cols.append(col)
        items = [{"t0": a, "t1": b, "label": "seizure"} for a, b in _runs([v == 1 for v in col])]
        tracks.append(track(f"annotator-{who.lower()}", f"Seizures (annotator {who})", "intervals", items,
                            ["seizure"], source=name))
    if len(cols) == 3:
        L = min(len(c) for c in cols)
        agree = [all(c[i] == 1 for c in cols) for i in range(L)]
        items = [{"t0": a, "t1": b, "label": "seizure"} for a, b in _runs(agree)]
        tracks.append(track("consensus", "Seizures (all three agree)", "intervals", items, ["seizure"],
                            source="annotations_2017_*.csv"))
    return tracks


HMS_VOTES = ["seizure_vote", "lpd_vote", "gpd_vote", "lrda_vote", "grda_vote", "other_vote"]
HMS_LABELS = ["seizure", "LPD", "GPD", "LRDA", "GRDA", "other"]


@adapter("hms")
def hms(entry: dict, rec) -> list:
    """train.csv rows of this eeg_id: each labels the central 10 s (20-30 s) of the 50-s window starting at
    eeg_label_offset_seconds."""
    labels = getattr(rec.source, "labels", None)
    if labels is None:
        return []
    rows = labels().get(stem(rec), [])
    items = []
    norm = {lab.lower(): lab for lab in HMS_LABELS}
    for r in rows:
        try:
            off = float(r.get("eeg_label_offset_seconds", "nan"))
            votes = [int(float(r.get(v, 0) or 0)) for v in HMS_VOTES]
        except ValueError:
            continue
        lab = str(r.get("expert_consensus", "")).strip()
        lab = norm.get(lab.lower(), lab)
        it = {"t0": off + 20.0, "t1": off + 30.0, "label": lab, "votes": votes}
        if r.get("label_id"):
            it["label_id"] = str(r["label_id"])
        items.append(it)
    if not items:
        return []
    return [track("votes", "Expert votes", "votes", items, HMS_LABELS, source="train.csv")]
