"""Temple University Hospital (TUH / NEDC) EEG corpora: TUSZ, TUAR, TUSL, TUEV, TUAB, TUEP.

File formats, as each corpus's AAREADME.txt describes them:

- `.csv` (csv_v1.0.0): '#' header lines (version, bname, duration, montage_file), then
  `channel,start_time,stop_time,label,confidence`. `channel` is a TCP derivation such as `FP1-F7` (named by the
  montage file of the recording's folder: 01_tcp_ar, 02_tcp_le, 03_tcp_ar_a, 04_tcp_le_a), or `TERM` for a row that
  applies to every channel. Times are seconds from the start of the EDF.
- `.csv_bi`: the same layout with `TERM` rows and two labels, `seiz` and `bckg` (TUSZ, TUEP).
- `.tse` / `.tse_agg`: a `version = tse_v1.0.0` line, then `start stop label probability` (TUSL; `.tse_agg` holds
  every sample of one EDF).
- `.rec` (TUEV): `channel,start,stop,code` with channel an index into the 22-pair TCP montage in the order of the
  README (0 = FP1-F7 ... 21 = P4-O2, montage.TCP_22) and code 1 spsw, 2 gped, 3 pled, 4 eyem, 5 artf, 6 bckg.
- TUAB and TUEP carry their recording-level label in the path only: edf/{train,eval}/{normal,abnormal}/... and
  {00_epilepsy,01_no_epilepsy}/...

Per-channel items keep the TCP derivation name in `channel` (the page highlights the row of that name). Background
(`bckg`) rows are dropped everywhere except TUSL, where `bckg` marks deliberately chosen complex-background samples.
"""

from __future__ import annotations

import csv
import io
import re

from ..montage import TCP_22
from .base import adapter, stem, text, track

TUEV_CODES = {1: "spsw", 2: "gped", 3: "pled", 4: "eyem", 5: "artf", 6: "bckg"}
TUEV_LABELS = ["spsw", "gped", "pled", "eyem", "artf"]
SEIZURE_LABELS = ["seiz", "fnsz", "gnsz", "spsz", "cpsz", "absz", "tnsz", "cnsz", "tcsz", "atsz", "mysz", "nesz"]
ARTIFACT_LABELS = ["eyem", "musc", "chew", "shiv", "elpp", "elst", "elec", "eyem_musc", "musc_elec", "eyem_elec",
                   "eyem_chew", "chew_musc", "chew_elec", "eyem_shiv", "shiv_elec"]
TUSL_LABELS = ["slow", "seiz", "bckg"]

# The NEDC label map (nedc_ann_eeg_tools_map_v01.txt) spelt out, for the `text` of an item.
NAMES = {
    "spsw": "spike and slow wave", "gped": "generalized periodic epileptiform discharge",
    "pled": "periodic lateralized epileptiform discharge", "eybl": "eye blink", "artf": "artifact",
    "bckg": "background", "seiz": "seizure", "fnsz": "focal non-specific seizure",
    "gnsz": "generalized non-specific seizure", "spsz": "simple partial seizure", "cpsz": "complex partial seizure",
    "absz": "absence seizure", "tnsz": "tonic seizure", "cnsz": "clonic seizure", "tcsz": "tonic-clonic seizure",
    "atsz": "atonic seizure", "mysz": "myoclonic seizure", "nesz": "non-epileptic seizure", "intr": "interesting",
    "slow": "slowing", "eyem": "eye movement", "chew": "chewing", "shiv": "shivering", "musc": "muscle",
    "elpp": "electrode pop", "elst": "electrostatic", "calb": "calibration", "hphs": "hyperventilation / photic",
    "trip": "tripod", "elec": "electrode artifact (pop, static or lead)",
}


def describe(label: str) -> str:
    """'eyem_musc' -> 'eye movement + muscle'; unknown codes are returned unchanged."""
    parts = [NAMES.get(p) for p in label.lower().split("_")]
    if label and all(parts):
        return " + ".join(parts)
    return NAMES.get(label.lower(), label)


# ---- parsers (pure: text in, rows out) ----

def parse_csv(s: str) -> list:
    """[(channel, {t0, t1, label, confidence})] of a TUH .csv / .csv_bi; channel as written ('FP1-F7', 'TERM')."""
    lines = [ln for ln in s.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []
    out = []
    for r in csv.DictReader(io.StringIO("\n".join(lines))):
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
        try:
            a, b = float(r["start_time"]), float(r["stop_time"])
        except (KeyError, ValueError, TypeError):
            continue
        it = {"t0": a, "t1": b, "label": r.get("label", "")}
        try:
            it["confidence"] = float(r.get("confidence", ""))
        except (ValueError, TypeError):
            pass
        out.append((r.get("channel", ""), it))
    return out


def parse_tse(s: str) -> list:
    """[{t0, t1, label, confidence}] of a .tse / .tse_bi / .tse_agg: 'start stop label probability' lines."""
    out = []
    for ln in s.splitlines():
        p = ln.split()
        if len(p) < 3 or p[0].lower().startswith("version"):
            continue
        try:
            a, b = float(p[0]), float(p[1])
        except ValueError:
            continue
        it = {"t0": a, "t1": b, "label": p[2]}
        if len(p) > 3:
            try:
                it["confidence"] = float(p[3])
            except ValueError:
                pass
        out.append(it)
    return out


def parse_rec(s: str, pairs: list = TCP_22) -> list:
    """[{t0, t1, label, channel}] of a TUEV .rec: 'channel_index,start,stop,code' lines. The index is 0-based into
    `pairs` (the README's TCP order); an index outside it leaves the item without a channel."""
    out = []
    for ln in s.splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) < 4:
            continue
        try:
            ch, a, b, code = int(float(p[0])), float(p[1]), float(p[2]), int(float(p[3]))
        except ValueError:
            continue
        it = {"t0": a, "t1": b, "label": TUEV_CODES.get(code, str(code))}
        if 0 <= ch < len(pairs):
            it["channel"] = "-".join(pairs[ch])
        out.append(it)
    return out


def channel_events(rows: list, keep_bckg: bool = False) -> list:
    """Per-channel items from parse_csv rows: `channel` upper-cased, TERM rows left without one."""
    items = []
    for ch, it in rows:
        if not keep_bckg and it["label"].lower() == "bckg":
            continue
        it = dict(it, text=describe(it["label"]))
        ch = (ch or "").strip().upper()
        if ch and ch != "TERM":
            it["channel"] = ch
        items.append(it)
    return items


def term_intervals(items: list, keep_bckg: bool = False) -> list:
    """Recording-level intervals: one item per distinct (t0, t1, label), background dropped unless kept."""
    seen, out = set(), []
    for it in items:
        if not keep_bckg and it["label"].lower() == "bckg":
            continue
        k = (round(it["t0"], 6), round(it["t1"], 6), it["label"])
        if k in seen:
            continue
        seen.add(k)
        out.append({k2: v for k2, v in dict(it, text=describe(it["label"])).items() if k2 != "channel"})
    return out


def merge_runs(items: list, gap: float = 1e-6) -> list:
    """Join items of the same channel and label that touch (TUEV labels 1 s windows) into one item, counting the
    windows in `windows`."""
    by: dict = {}
    for it in sorted(items, key=lambda d: (d.get("channel", ""), d["label"], d["t0"], d["t1"])):
        key = (it.get("channel", ""), it["label"])
        runs = by.setdefault(key, [])
        if runs and it["t0"] <= runs[-1]["t1"] + gap:
            runs[-1]["t1"] = max(runs[-1]["t1"], it["t1"])
            runs[-1]["windows"] += 1
        else:
            runs.append(dict(it, windows=1))
    return [it for runs in by.values() for it in runs]


def path_labels(rid: str) -> dict:
    """Recording-level labels written in a TUH path: {"abnormal": "normal"|"abnormal", "epilepsy":
    "epilepsy"|"no_epilepsy", "split": "train"|"dev"|"eval", "montage": "01_tcp_ar"...} (keys only when found)."""
    out = {}
    for part in rid.replace("\\", "/").split("/")[:-1]:
        p = part.lower()
        if p in ("normal", "abnormal"):
            out["abnormal"] = p
        elif re.fullmatch(r"\d\d_(no_)?epilepsy", p):
            out["epilepsy"] = p.split("_", 1)[1]
        elif p in ("train", "dev", "eval"):
            out["split"] = p
        elif re.fullmatch(r"\d\d_tcp_(ar|le)(_a)?", p):
            out["montage"] = p
    return out


# ---- adapters ----

def _read(rec, name: str) -> str:
    return text(rec.read_sibling(name))


def _csv_tracks(rec, base: str, names: set, *, channel_id: str, channel_name: str, channel_labels: list,
                term_id: str = "", term_name: str = "", keep_bckg: bool = False) -> list:
    out = []
    if term_id and base + ".csv_bi" in names:
        items = term_intervals([it for _, it in parse_csv(_read(rec, base + ".csv_bi"))], keep_bckg)
        out.append(track(term_id, term_name, "intervals", items, ["seiz"], source=base + ".csv_bi"))
    if base + ".csv" in names:
        items = channel_events(parse_csv(_read(rec, base + ".csv")), keep_bckg)
        out.append(track(channel_id, channel_name, "events", items, channel_labels, source=base + ".csv"))
    return out


@adapter("tusz")
def tusz(entry: dict, rec) -> list:
    """TUSZ (and TUEP's TUSZ-style files): <stem>.csv_bi -> recording-level seizure intervals; <stem>.csv ->
    per-channel seizure events labelled by seizure type."""
    base = stem(rec)
    return _csv_tracks(rec, base, set(rec.sibling_names()), channel_id="tusz-channels",
                       channel_name="Seizure type by channel", channel_labels=SEIZURE_LABELS,
                       term_id="tusz-seizures", term_name="Seizures")


@adapter("tuar")
def tuar(entry: dict, rec) -> list:
    """TUAR: <stem>.csv -> per-channel artifacts (eyem, musc, chew, shiv, elpp, elec and combinations such as
    eyem_musc); <stem>_seiz.csv, when present, -> per-channel seizure events."""
    base = stem(rec)
    names = set(rec.sibling_names())
    out = _csv_tracks(rec, base, names, channel_id="tuar-artifacts", channel_name="Artifacts by channel",
                      channel_labels=ARTIFACT_LABELS)
    if base + "_seiz.csv" in names:
        items = channel_events(parse_csv(_read(rec, base + "_seiz.csv")))
        out.append(track("tuar-seizures", "Seizures by channel", "events", items, SEIZURE_LABELS,
                         source=base + "_seiz.csv"))
    return out


@adapter("tusl")
def tusl(entry: dict, rec) -> list:
    """TUSL: recording-level 10 s samples of slowing (slow), seizure (seiz) and complex background (bckg, kept).
    The README calls every TUSL annotation term-based and <stem>.tse_agg the aggregate of one EDF's samples, so
    that is read first (one file in v2.0.1 is spelt .tse_ag); without it the per-sample <stem>_NN.tse files are
    joined, and without those <stem>.csv is collapsed to its distinct intervals."""
    base = stem(rec)
    names = set(rec.sibling_names())
    items, src = [], ""
    for ext in (".tse_agg", ".tse_ag"):
        if base + ext in names:
            items, src = parse_tse(_read(rec, base + ext)), base + ext
            break
    if not src:
        parts = sorted(n for n in names if re.fullmatch(re.escape(base) + r"_\d+\.tse", n))
        if parts:
            for n in parts:
                items += parse_tse(_read(rec, n))
            src = f"{base}_NN.tse ({len(parts)} files)"
    if not src and base + ".csv" in names:
        items, src = [it for _, it in parse_csv(_read(rec, base + ".csv"))], base + ".csv"
    if not src:
        return []
    items = term_intervals(items, keep_bckg=True)
    for it in items:
        if it["label"].lower() == "bckg":
            it["text"] = "complex background"
    return [track("tusl", "Slowing / seizure / complex background", "intervals", items, TUSL_LABELS, source=src)]


@adapter("tuev")
def tuev(entry: dict, rec) -> list:
    """TUEV: <stem>.rec -> per-channel events (spsw, gped, pled, eyem, artf; bckg dropped), the 1 s windows of one
    channel and class joined into runs."""
    base = stem(rec)
    if base + ".rec" not in set(rec.sibling_names()):
        return []
    items = [dict(it, text=describe(it["label"])) for it in parse_rec(_read(rec, base + ".rec"))
             if it["label"] != "bckg"]
    return [track("tuev", "Events by channel", "events", merge_runs(items), TUEV_LABELS, source=base + ".rec")]


def _tag(tid: str, name: str, label: str, rec, text_: str, source: str) -> dict:
    t = track(tid, name, "intervals", [{"t0": 0.0, "t1": rec.duration_s, "label": label, "text": text_}],
              source=source)
    t["bands"] = False  # a whole-recording label: a lane, not a tint over every trace
    return t


@adapter("tuab")
def tuab(entry: dict, rec) -> list:
    """TUAB: normal / abnormal from edf/{train,eval}/{normal,abnormal}/..., as one whole-recording interval."""
    lab = path_labels(rec.id)
    if "abnormal" not in lab:
        return []
    split = lab.get("split", "")
    return [_tag("tuab", "Normal / abnormal", lab["abnormal"], rec, f"{lab['abnormal']} ({split} set)" if split
                 else lab["abnormal"], "path")]


@adapter("tuep")
def tuep(entry: dict, rec) -> list:
    """TUEP: epilepsy / no_epilepsy from {00_epilepsy,01_no_epilepsy}/..., as one whole-recording interval. TUEP's
    TUSZ-style seizure files are read by the `tusz` adapter."""
    lab = path_labels(rec.id)
    if "epilepsy" not in lab:
        return []
    return [_tag("tuep", "Epilepsy / no epilepsy", lab["epilepsy"], rec, lab["epilepsy"].replace("_", " "), "path")]


@adapter("tuh")
def tuh(entry: dict, rec) -> list:
    """Any TUH sidecar next to the EDF, without knowing the corpus: .csv (per channel), .csv_bi or .tse_bi / .tse
    (seizure intervals), .rec (TUEV classes)."""
    base = stem(rec)
    names = set(rec.sibling_names())
    out = []
    if base + ".csv" in names:
        items = channel_events(parse_csv(_read(rec, base + ".csv")))
        out.append(track("tuh-events", "Events (per channel)", "events", items, source=base + ".csv"))
    if base + ".csv_bi" in names:
        items = term_intervals([it for _, it in parse_csv(_read(rec, base + ".csv_bi"))])
        out.append(track("tuh-seizures", "Seizures", "intervals", items, source=base + ".csv_bi"))
    for ext in (".tse_bi", ".tse"):
        if base + ext in names and not any(t["id"] == "tuh-seizures" for t in out):
            items = term_intervals(parse_tse(_read(rec, base + ext)))
            out.append(track("tuh-seizures", "Seizures", "intervals", items, source=base + ext))
    if base + ".rec" in names:
        items = [dict(it, text=describe(it["label"])) for it in parse_rec(_read(rec, base + ".rec"))
                 if it["label"] != "bckg"]
        out.append(track("tuh-rec", "Events (TUEV)", "events", items, TUEV_LABELS, source=base + ".rec"))
    return out
