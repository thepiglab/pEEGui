"""Electrode names, channel kinds and montages (pure functions).

Name normalisation follows the rules the lab's EEG models use for channel names: strip an `EEG ` (EOG/ECG/EMG) prefix
and a reference suffix (-REF, -LE, -AR, -AVG, -AV, -M1, -M2, -CAR), upper-case, and read the modern 10-10 temporal
names as the old 10-20 ones (T7=T3, T8=T4, P7=T5, P8=T6).

Montages are built on a graph whose nodes are electrodes and references: a recorded channel "FP1-REF" is an edge
from FP1 to REF carrying V(FP1) - V(REF), and a bipolar channel "FP1-F7" an edge from FP1 to F7. Any potential
difference between two nodes of one connected component is the sum of the edges on a path between them, which
derives bipolar montages from referential recordings, the transverse montage from a longitudinal bipolar one, and
the average reference from either.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field

import numpy as np

TEN_TWENTY = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T3", "C3", "CZ", "C4", "T4", "T5", "P3", "PZ", "P4",
              "T6", "O1", "O2"]
EXTRA = ["A1", "A2", "M1", "M2", "T1", "T2", "FPZ", "OZ"]
TEN_TEN = ["AF3", "AF4", "AF7", "AF8", "AFZ", "F1", "F2", "F5", "F6", "F9", "F10", "FC1", "FC2", "FC3", "FC4", "FC5",
           "FC6", "FCZ", "FT7", "FT8", "FT9", "FT10", "C1", "C2", "C5", "C6", "CP1", "CP2", "CP3", "CP4", "CP5", "CP6",
           "CPZ", "TP7", "TP8", "TP9", "TP10", "P1", "P2", "P5", "P6", "P9", "P10", "PO3", "PO4", "PO7", "PO8", "POZ",
           "IZ", "O9", "O10", "T9", "T10", "AF1", "AF2", "AF5", "AF6", "FT11", "FT12", "PO1", "PO2", "PO5", "PO6",
           "PO9", "PO10", "FFT9H", "FFT10H", "NZ", "LPA", "RPA"]
ELECTRODES = set(TEN_TWENTY + EXTRA + TEN_TEN)
EARS = {"A1", "A2", "M1", "M2"}  # left out of the common average
REF_NODES = {"REF", "LE", "AR", "AVG", "AV", "CAR", "REFERENCE"}
ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}

_PREFIX = re.compile(r"^(EEG|EOG|ECG|EKG|EMG)\s+", re.IGNORECASE)
_SUFFIX = re.compile(r"[-_\s]*(REF|LE|AR|AVG|AV|M1|M2|CAR)$", re.IGNORECASE)
_DUP = re.compile(r"-\d+$")


def normalize_name(raw_name: str) -> str:
    """'EEG FP1-REF' -> 'FP1', 'EEG T7' -> 'T3', 'Fp1' -> 'FP1', 'Fc5.' -> 'FC5'."""
    name = _PREFIX.sub("", raw_name.strip()).strip().rstrip(".").strip()
    name = _SUFFIX.sub("", name).strip().upper()
    return ALIASES.get(name, name)


def _node(part: str) -> str:
    p = part.strip().rstrip(".").strip().upper()
    return ALIASES.get(p, p)


def parse_label(label: str) -> tuple[str, str] | None:
    """(a, b) when the channel carries V(a) - V(b): ('FP1', 'REF') for 'EEG FP1-REF', ('FP1', 'F7') for 'FP1-F7',
    ('FP1', '') for a bare 'EEG Fp1' (unstated reference). None when the label names no known electrode."""
    base = _PREFIX.sub("", label.strip()).strip()
    if base.count("-") >= 2:
        base = _DUP.sub("", base)  # duplicate suffix, e.g. CHB-MIT "T8-P8-0"
    parts = [p for p in re.split(r"\s*-\s*", base) if p != ""] if "-" in base else [base]
    if len(parts) == 1:
        a = _node(re.sub(r"\s+", "", parts[0]))
        if a in ELECTRODES:
            return a, ""
        return None
    if len(parts) != 2:
        return None
    a, b = _node(parts[0]), _node(parts[1])
    if a not in ELECTRODES:
        return None
    if b in ELECTRODES or b in REF_NODES:
        return a, b
    return None


def guess_kind(label: str) -> str:
    """eeg / eog / ecg / emg / other from the label."""
    u = label.strip().upper()
    toks = [t for t in re.split(r"[\s\-_./]+", u) if t]
    if any(re.fullmatch(r"(ECG|EKG)\d*[A-Z]?", t) for t in toks) or u.startswith("ECG") or u.startswith("EKG"):
        return "ecg"
    if any(t in ("EOG", "LOC", "ROC", "HEOG", "VEOG", "EOGL", "EOGR") or re.fullmatch(r"EOG\d*[LRHV]?", t)
           for t in toks):
        return "eog"
    if any(t in ("EMG", "CHIN", "SUBMENTAL") or re.fullmatch(r"EMG\d*", t) for t in toks):
        return "emg"
    if u.startswith("EOG"):
        return "eog"
    if u.startswith("EMG"):
        return "emg"
    p = parse_label(label)
    if p is not None and (p[1] == "" or p[1] in ELECTRODES or p[1] in REF_NODES):
        if p[0] in ("E1", "E2"):
            return "eog"
        return "eeg"
    if u.startswith("EEG") and not any(t in ("PHOTIC", "IBI", "BURSTS", "SUPPR", "SPO2", "HR", "RESP", "STATUS",
                                             "TRIGGER", "EVENT", "MARKER") for t in toks):
        return "eeg"
    return "other"


# ---- montage templates (pairs named with the old 10-20 temporal names) ----

BANANA = [  # ACNS LB-18.1: left temporal, left parasagittal, midline, right parasagittal, right temporal
    [("FP1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1")],
    [("FP1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1")],
    [("FZ", "CZ"), ("CZ", "PZ")],
    [("FP2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2")],
    [("FP2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2")],
]
TRANSVERSE = [  # ACNS TB-18.1: front to back, each row left to right
    [("F7", "FP1"), ("FP1", "FP2"), ("FP2", "F8")],
    [("F7", "F3"), ("F3", "FZ"), ("FZ", "F4"), ("F4", "F8")],
    [("T3", "C3"), ("C3", "CZ"), ("CZ", "C4"), ("C4", "T4")],
    [("T5", "P3"), ("P3", "PZ"), ("PZ", "P4"), ("P4", "T6")],
    [("T5", "O1"), ("O1", "O2"), ("O2", "T6")],
]
TCP = [  # TUH temporal central parasagittal: the 22 TCP pairs in the TUH corpus order
    [("FP1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1")],
    [("FP2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2")],
    [("A1", "T3"), ("T3", "C3"), ("C3", "CZ"), ("CZ", "C4"), ("C4", "T4"), ("T4", "A2")],
    [("FP1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1")],
    [("FP2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2")],
]
TCP_22 = [p for chain in TCP for p in chain]

MONTAGES = {"raw": "As recorded", "avg": "Average reference", "banana": "Double banana",
            "transverse": "Transverse", "tcp": "TCP (TUH)"}
BIPOLAR = {"banana": BANANA, "transverse": TRANSVERSE, "tcp": TCP}


@dataclass
class Montage:
    id: str
    name: str
    matrix: np.ndarray  # float32 [C_out, C_in]
    channels: list  # [{name, kind, unit, group}]
    available: bool
    missing: list = field(default_factory=list)
    why: str = ""

    @property
    def inputs(self) -> np.ndarray:
        """Indices of the input channels that any output uses."""
        if self.matrix.size == 0:
            return np.zeros(0, np.int64)
        return np.flatnonzero(np.any(self.matrix != 0, axis=0))

    def describe(self) -> dict:
        d = {"id": self.id, "name": self.name, "available": self.available, "missing": list(self.missing),
             "channels": [dict(c) for c in self.channels] if self.available else []}
        if self.why:
            d["why"] = self.why
        return d


class _Graph:
    def __init__(self, labels: list, kinds: list):
        self.n = len(labels)
        self.adj: dict = {}
        self.edge: dict = {}  # (a, b) -> channel index, first occurrence
        self.ref: dict = {}  # electrode -> (channel index, reference node) for referential channels
        for i, (lab, kind) in enumerate(zip(labels, kinds)):
            if kind != "eeg":
                continue
            p = parse_label(lab)
            if p is None:
                continue
            a, b = p
            if a == b:
                continue
            nb = b if b in ELECTRODES else "REF:" + b
            if b not in ELECTRODES:
                self.ref.setdefault(a, (i, nb))
            self.edge.setdefault((a, nb), i)
            self.adj.setdefault(a, []).append((nb, i, -1.0))  # pot(nb) = pot(a) - x_i
            self.adj.setdefault(nb, []).append((a, i, 1.0))  # pot(a) = pot(nb) + x_i
        self.pot: dict = {}
        self.comp: dict = {}
        order = sorted(self.adj, key=lambda k: (-len(self.adj[k]), k))
        for c, root in enumerate(order):
            if root in self.pot:
                continue
            self.pot[root] = {}
            self.comp[root] = c
            q = deque([root])
            while q:
                u = q.popleft()
                for v, i, s in self.adj[u]:
                    if v in self.pot:
                        continue
                    pv = dict(self.pot[u])
                    pv[i] = pv.get(i, 0.0) + s
                    if pv[i] == 0.0:
                        del pv[i]
                    self.pot[v] = pv
                    self.comp[v] = c
                    q.append(v)

    def electrodes(self) -> list:
        return [k for k in self.pot if not k.startswith("REF:")]

    def vec(self, terms: dict) -> np.ndarray:
        v = np.zeros(self.n, np.float64)
        for i, c in terms.items():
            v[i] += c
        return v

    def pair(self, a: str, b: str) -> np.ndarray | None:
        """Row vector for V(a) - V(b), or None when the recording cannot form it."""
        ra, rb = self.ref.get(a), self.ref.get(b)
        if ra and rb and ra[1] == rb[1]:
            v = np.zeros(self.n)
            v[ra[0]] += 1.0
            v[rb[0]] -= 1.0
            return v
        if (a, b) in self.edge:
            v = np.zeros(self.n)
            v[self.edge[(a, b)]] = 1.0
            return v
        if (b, a) in self.edge:
            v = np.zeros(self.n)
            v[self.edge[(b, a)]] = -1.0
            return v
        if a in self.pot and b in self.pot and self.comp[a] == self.comp[b]:
            v = self.vec(self.pot[a]) - self.vec(self.pot[b])
            v[np.abs(v) < 1e-9] = 0.0
            return v if np.any(v) else None
        return None


def _passthrough(labels: list, kinds: list, units: list) -> tuple[list, list]:
    rows, chans = [], []
    for i, (lab, kind) in enumerate(zip(labels, kinds)):
        if kind == "eeg":
            continue
        v = np.zeros(len(labels))
        v[i] = 1.0
        rows.append(v)
        chans.append({"name": lab, "kind": kind, "unit": units[i], "group": -1})
    return rows, chans


def build(labels: list, kinds: list, montage_id: str, units: list | None = None) -> Montage:
    """Montage `montage_id` (raw, avg, banana, transverse, tcp) of a recording with these channel labels/kinds."""
    n = len(labels)
    units = list(units) if units is not None else ["uV" if k != "other" else "" for k in kinds]
    if montage_id not in MONTAGES:
        raise KeyError(f"unknown montage {montage_id!r} (choose from {', '.join(MONTAGES)})")
    name = MONTAGES[montage_id]
    if montage_id == "raw":
        chans = [{"name": lab, "kind": k, "unit": u, "group": 0} for lab, k, u in zip(labels, kinds, units)]
        return Montage("raw", name, np.eye(n, dtype=np.float32), chans, available=n > 0,
                       why="" if n else "recording has no signal channels")
    g = _Graph(labels, kinds)
    p_rows, p_chans = _passthrough(labels, kinds, units)
    rows, chans, missing = [], [], []
    if montage_id == "avg":
        el = g.electrodes()
        comps: dict = {}  # component -> its scalp electrodes
        for e in el:
            if e not in EARS:
                comps.setdefault(g.comp[e], []).append(e)
        scalp, members = [], []
        if comps:
            best = max(comps, key=lambda c: len(comps[c]))
            scalp = comps[best]
            members = [e for e in el if g.comp[e] == best]
        order = {e: i for i, e in enumerate(TEN_TWENTY + EXTRA + TEN_TEN)}
        members.sort(key=lambda e: (order.get(e, 10_000), e))
        n_1020 = sum(e in TEN_TWENTY for e in scalp)
        missing = [e for e in TEN_TWENTY if e not in scalp]
        ok = len(scalp) >= 3 and (n_1020 >= len(TEN_TWENTY) / 2 or len(scalp) >= 16)
        if ok:
            mean = np.mean([g.vec(g.pot[e]) for e in scalp], axis=0)
            for e in members:
                v = g.vec(g.pot[e]) - mean
                v[np.abs(v) < 1e-9] = 0.0
                rows.append(v)
                chans.append({"name": e, "kind": "eeg", "unit": "uV", "group": 0})
        why = "" if ok else (f"only {len(scalp)} scalp electrodes can be referred to a common reference"
                             if scalp else "no scalp electrodes with a known name and reference")
    else:
        chains = BIPOLAR[montage_id]
        total = 0
        for gi, chain in enumerate(chains):
            for a, b in chain:
                total += 1
                v = g.pair(a, b)
                if v is None:
                    missing.append(f"{a}-{b}")
                    continue
                rows.append(v)
                chans.append({"name": f"{a}-{b}", "kind": "eeg", "unit": "uV", "group": gi})
        made = total - len(missing)
        ok = made > 0 and made * 2 >= total
        why = "" if ok else f"only {made} of {total} derivations can be formed from this recording"
    if not ok:
        return Montage(montage_id, name, np.zeros((0, n), np.float32), [], False, missing, why)
    rows += p_rows
    chans += p_chans
    m = np.array(rows, dtype=np.float32).reshape(len(rows), n)
    return Montage(montage_id, name, m, chans, True, missing, "")


def build_all(labels: list, kinds: list, units: list | None = None) -> list:
    return [build(labels, kinds, mid, units) for mid in MONTAGES]


def apply(matrix: np.ndarray, x: np.ndarray) -> np.ndarray:
    """matrix [C_out, C_in] @ x [C_in, n], where an output is NaN only where an input it uses is NaN."""
    nan = np.isnan(x)
    if not nan.any():
        return (matrix @ x).astype(np.float32, copy=False)
    y = matrix @ np.where(nan, 0.0, x).astype(np.float32)
    bad = (matrix != 0).astype(np.float32) @ nan.astype(np.float32)
    y[bad > 0] = np.nan
    return y.astype(np.float32, copy=False)
