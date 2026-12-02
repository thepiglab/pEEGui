"""Built-in generated recordings, so the viewer works before any dataset is registered.

Every sample is a deterministic function of the recording id, the electrode and the sample index, and a read
generates only the requested span (noise comes in fixed chunks seeded by chunk number), so an 8-hour recording
costs nothing until it is drawn.
"""

from __future__ import annotations

import math
import zlib

import numpy as np

from .errors import NotFound
from .montage import TEN_TWENTY
from .sources import DatasetSource, Recording, item

CHUNK = 4096
_KERNEL = np.exp(-np.arange(48) / 6.0)
_KERNEL /= np.sqrt((_KERNEL ** 2).sum())

ROUTINE_ELECTRODES = TEN_TWENTY + ["A1", "A2"]
CHB_LABELS = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4",
              "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ", "P7-T7", "T7-FT9",
              "FT9-FT10", "FT10-T8", "T8-P8"]
_OLD = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}

RECORDINGS = {
    "routine_10min": {"fs": 256.0, "duration": 600.0, "kind": "routine",
                      "about": "21 referential 10-20 channels + ECG, 256 Hz: alpha bursts, blinks, sharp waves, "
                               "a rhythmic seizure at 300-345 s, 60 Hz hum"},
    "bipolar_5min": {"fs": 256.0, "duration": 300.0, "kind": "bipolar",
                     "about": "CHB-MIT-style longitudinal bipolar channels + ECG, 256 Hz: seizure at 120-160 s"},
    "overnight_8h": {"fs": 100.0, "duration": 8 * 3600.0, "kind": "sleep",
                     "about": "8-hour sleep recording at 100 Hz (C3-M2, C4-M1, O1-M2, two EOG, chin EMG) "
                              "following a generated hypnogram"},
}
SEIZURE = {"routine_10min": (300.0, 345.0), "bipolar_5min": (120.0, 160.0)}
SHARP_WAVES = [120.4, 185.2, 410.7, 512.9]
STAGE_LABELS = ["W", "R", "N1", "N2", "N3"]


def _h(*vals) -> float:
    """Deterministic hash to [0, 1)."""
    return (zlib.crc32(repr(vals).encode()) & 0xFFFFFFFF) / 2.0 ** 32


def _seed(*vals) -> int:
    return zlib.crc32(repr(vals).encode()) & 0x7FFFFFFF


def noise(seed: int, s0: int, s1: int, white: float = 0.35) -> np.ndarray:
    """Coloured noise with unit-ish variance on samples [s0, s1), generated chunk by chunk."""
    c0, c1 = s0 // CHUNK - 1, (s1 - 1) // CHUNK
    w = np.concatenate([np.random.default_rng([seed, c + 1]).standard_normal(CHUNK) for c in range(c0, c1 + 1)])
    low = np.convolve(w, _KERNEL)[: len(w)]
    y = low + white * w
    off = s0 - c0 * CHUNK
    return y[off: off + (s1 - s0)]


def hypnogram(rid: str, n_epochs: int) -> list:
    """Stage index (into STAGE_LABELS) per 30-s epoch: 90-min cycles, deep sleep early, REM late."""
    out = []
    e = 0
    cycle = 0
    while e < n_epochs:
        if cycle == 0:
            plan = [("W", 20), ("N1", 6)]
        else:
            plan = []
        deep = max(4, 40 - 12 * cycle)
        rem = min(40, 8 + 10 * cycle)
        plan += [("N2", 30), ("N3", deep), ("N2", 20), ("R", rem), ("W", 2 if cycle % 2 else 1), ("N1", 4)]
        for st, n in plan:
            n = max(1, int(n * (0.8 + 0.4 * _h(rid, cycle, st))))
            out += [STAGE_LABELS.index(st)] * n
            e += n
        cycle += 1
    out = out[:n_epochs]
    out[-8:] = [0] * min(8, len(out))
    return out


class SyntheticRecording(Recording):
    fmt = "synthetic"

    def __init__(self, source, rid: str):
        super().__init__(source, rid)
        spec = RECORDINGS[rid]
        self.spec = spec
        self.kind = spec["kind"]
        self.fs = spec["fs"]
        self.n_samples = int(spec["duration"] * self.fs)
        self.notes = ["generated signals: " + spec["about"]]
        self.equipment = "eegview synthetic generator"
        self.terms = []  # per channel: dict electrode -> coefficient, or a special generator name
        if self.kind == "routine":
            for e in ROUTINE_ELECTRODES:
                self._add(f"EEG {e.title()}-REF", "eeg", "uV", {e: 1.0})
            self._add("ECG", "ecg", "uV", "ecg")
        elif self.kind == "bipolar":
            for lab in CHB_LABELS:
                a, b = lab.split("-")
                self._add(lab, "eeg", "uV", {_OLD.get(a, a): 1.0, _OLD.get(b, b): -1.0})
            self._add("ECG", "ecg", "uV", "ecg")
        else:
            self._add("EEG C3-M2", "eeg", "uV", {"C3": 1.0, "M2": -1.0})
            self._add("EEG C4-M1", "eeg", "uV", {"C4": 1.0, "M1": -1.0})
            self._add("EEG O1-M2", "eeg", "uV", {"O1": 1.0, "M2": -1.0})
            self._add("EOG E1-M2", "eog", "uV", {"E1": 1.0, "M2": -1.0})
            self._add("EOG E2-M1", "eog", "uV", {"E2": 1.0, "M1": -1.0})
            self._add("EMG chin", "emg", "uV", "emg")
            self.stages = hypnogram(rid, int(math.ceil(spec["duration"] / 30.0)))

    def _add(self, label, kind, unit, terms):
        self.labels.append(label)
        self.kinds.append(kind)
        self.units.append(unit)
        self.rates.append(self.fs)
        self.terms.append(terms)

    # -- generators --
    def _near(self, t: np.ndarray, c: float, half: float) -> slice:
        """Slice of the base-grid times t (uniform from t[0]) within c +- half."""
        a = max(0, int(math.floor((c - half - t[0]) * self.fs)))
        b = min(len(t), int(math.ceil((c + half - t[0]) * self.fs)) + 1)
        return slice(a, max(a, b))

    def _ecg(self, t: np.ndarray) -> np.ndarray:
        rr = 0.82
        j0 = int(max(0, math.floor((t[0] - 1.0) / rr)))
        j1 = int(math.ceil((t[-1] + 1.0) / rr)) + 1
        y = np.zeros_like(t)
        for j in range(j0, j1):
            c = 0.4 + rr * j + 0.03 * math.sin(j)
            if c < t[0] - 0.6 or c > t[-1] + 0.6:
                continue
            m = self._near(t, c, 0.6)
            d = t[m] - c
            y[m] += (1000 * np.exp(-(d / 0.012) ** 2) - 150 * np.exp(-((d + 0.035) / 0.01) ** 2)
                     - 200 * np.exp(-((d - 0.03) / 0.012) ** 2) + 250 * np.exp(-((d - 0.25) / 0.045) ** 2)
                     + 80 * np.exp(-((d + 0.18) / 0.03) ** 2))
        return y

    def _routine(self, e: str, k: np.ndarray, t: np.ndarray, s0: int, s1: int) -> np.ndarray:
        rid = self.id
        ear = e in ("A1", "A2")
        y = (5.0 if ear else 11.0) * noise(_seed(rid, e), s0, s1)
        # alpha bursts, posterior
        wa = {"O1": 1.0, "O2": 1.0, "P3": 0.7, "P4": 0.7, "PZ": 0.75, "T5": 0.6, "T6": 0.6, "C3": 0.3, "C4": 0.3,
              "CZ": 0.3}.get(e, 0.08)
        env = np.clip(np.sin(2 * np.pi * t / 13.0 + 1.3) * 1.4 - 0.4, 0, 1) ** 2
        y += 35 * wa * env * np.sin(2 * np.pi * (10 * t + 0.3 * 40 / (2 * np.pi) * np.sin(2 * np.pi * t / 40)))
        # blinks
        wb = {"FP1": 1.0, "FP2": 1.0, "F3": 0.35, "F4": 0.35, "FZ": 0.35, "F7": 0.45, "F8": 0.45}.get(e, 0.0)
        if wb:
            for c, amp in self.blinks(t[0] - 1, t[-1] + 1):
                m = self._near(t, c, 0.6)
                y[m] += wb * amp * np.exp(-0.5 * ((t[m] - c) / 0.12) ** 2)
        # sharp waves at F7
        ws = {"F7": 1.0, "T3": 0.6, "FP1": 0.3, "F3": 0.25}.get(e, 0.0)
        if ws and self.kind == "routine":
            for c in SHARP_WAVES:
                if t[0] - 1 < c < t[-1] + 1:
                    m = self._near(t, c, 0.8)
                    d = t[m] - c
                    y[m] += ws * (-90 * np.exp(-(d / 0.03) ** 2) + 35 * np.exp(-((d - 0.18) / 0.09) ** 2))
        # rhythmic seizure
        a, b = SEIZURE.get(rid, (None, None))
        if a is not None and t[-1] > a and t[0] < b:
            wz = {"F7": 1.0, "T3": 1.0, "T5": 0.9, "FP1": 0.7, "F3": 0.8, "C3": 0.8, "P3": 0.7, "O1": 0.6,
                  "FZ": 0.6, "CZ": 0.6, "PZ": 0.5, "A1": 0.3, "A2": 0.15}.get(e, 0.4)
            m = (t >= a) & (t < b)
            tau = t[m] - a
            ramp = np.clip(tau / 5.0, 0, 1) * np.clip((b - a - tau) / 5.0, 0, 1)
            ph = 3.5 * tau - 0.5 * tau ** 2 / (b - a)
            u = ph - np.floor(ph)
            wave = -1.6 * np.exp(-((u - 0.1) / 0.035) ** 2) + 0.8 * np.exp(-((u - 0.5) / 0.18) ** 2)
            y[m] += 120 * wz * ramp * wave
        # mains hum
        y += (6.0 * (0.8 + 0.4 * _h(rid, e, "hum"))) * np.sin(2 * np.pi * 60.0 * t) + 1.0 * np.sin(
            2 * np.pi * 120.0 * t + 0.4)
        if e in ("A1", "A2", "T3", "T4"):
            y += 0.01 * self._ecg(t)
        return y

    def _sleep(self, e: str, k: np.ndarray, t: np.ndarray, s0: int, s1: int) -> np.ndarray:
        rid = self.id
        st = np.asarray(self.stages, np.int64)[np.minimum(k // int(30 * self.fs), len(self.stages) - 1)]
        W, R, N1, N2, N3 = range(5)
        if e in ("M1", "M2"):
            return 3.0 * noise(_seed(rid, e), s0, s1)
        if e in ("E1", "E2"):
            sign = 1.0 if e == "E1" else -1.0
            y = 8.0 * noise(_seed(rid, e), s0, s1)
            sac = np.sign(np.sin(2 * np.pi * t / 2.7 + 2 * np.sin(t / 3.1))) * np.abs(np.sin(2 * np.pi * t / 2.7))
            y += sign * 60 * sac * (st == R) + sign * 25 * np.sin(2 * np.pi * t / 9.0) * (st == W)
            y += 15 * np.sin(2 * np.pi * 0.3 * t) * (st == N1)
            return y
        base = {W: 9.0, R: 9.0, N1: 11.0, N2: 13.0, N3: 15.0}
        amp = np.choose(st, [base[i] for i in range(5)])
        y = amp * noise(_seed(rid, e), s0, s1)
        wo = 1.0 if e == "O1" else 0.4
        y += 25 * wo * np.sin(2 * np.pi * 10 * t) * (st == W) * (0.5 + 0.5 * np.sin(2 * np.pi * t / 7))
        y += 18 * np.sin(2 * np.pi * 6 * t + 0.5 * np.sin(t)) * ((st == N1) | (st == R))
        sp = np.clip(np.sin(2 * np.pi * t / 8.3) * 6 - 5, 0, 1)  # spindle envelope, ~1 s every 8 s
        y += 30 * sp * np.sin(2 * np.pi * 13 * t) * (st == N2) * (1.0 if e != "O1" else 0.4)
        y += (70 * np.sin(2 * np.pi * 0.9 * t) + 35 * np.sin(2 * np.pi * 0.55 * t + 1)) * (st == N3)
        kc = np.clip(np.sin(2 * np.pi * t / 23.0) * 25 - 24, 0, 1)
        y += -100 * kc * np.sin(2 * np.pi * t / 0.8) * (st == N2)
        return y

    def _emg(self, k, t, s0, s1):
        st = np.asarray(self.stages, np.int64)[np.minimum(k // int(30 * self.fs), len(self.stages) - 1)]
        amp = np.choose(st, [20.0, 2.0, 10.0, 7.0, 5.0])
        return amp * noise(_seed(self.id, "emg"), s0, s1, white=3.0)

    def blinks(self, t0: float, t1: float) -> list:
        out = []
        j0 = max(0, int((t0 - 5) / 5.5))
        j1 = int((t1 + 5) / 5.5) + 1
        for j in range(j0, j1):
            c = 2.0 + 5.5 * j + 2.5 * _h(self.id, "blink", j)
            if t0 <= c <= t1 and c < self.duration_s:
                out.append((c, 120.0 * (1 + 0.3 * _h(self.id, "amp", j))))
        return out

    def _read(self, s0, s1, idx):
        k = np.arange(s0, s1, dtype=np.int64)
        t = k / self.fs
        cache: dict = {}

        def el(e):
            if e not in cache:
                cache[e] = (self._sleep if self.kind == "sleep" else self._routine)(e, k, t, s0, s1)
            return cache[e]
        out = np.empty((len(idx), s1 - s0), np.float32)
        for j, i in enumerate(idx):
            terms = self.terms[i]
            if terms == "ecg":
                out[j] = self._ecg(t) + 20 * noise(_seed(self.id, "ecg"), s0, s1, white=0.2)
            elif terms == "emg":
                out[j] = self._emg(k, t, s0, s1)
            else:
                y = np.zeros(s1 - s0)
                for e, c in terms.items():
                    y += c * el(e)
                out[j] = y
        return out

    # -- annotations --
    def tracks(self) -> list:
        rid = self.id
        out = []
        if rid in SEIZURE:
            a, b = SEIZURE[rid]
            out.append({"id": "seizures", "name": "Seizures", "kind": "intervals", "source": "synthetic",
                        "labels": ["seizure"], "items": [{"t0": a, "t1": b, "label": "seizure"}]})
        if self.kind in ("routine", "bipolar"):
            ev = [{"t0": round(c, 3), "t1": round(c + 0.3, 3), "label": "blink", "channel": "FP1"}
                  for c, _ in self.blinks(0, self.duration_s)]
            if self.kind == "routine":
                ev += [{"t0": c - 0.05, "t1": c + 0.1, "label": "sharp wave", "channel": "F7"} for c in SHARP_WAVES]
            a, b = SEIZURE[rid]
            tau = 0.0
            while tau < 10.0:  # the first spikes of the seizure, one per cycle
                c = a + tau
                ev.append({"t0": round(c, 3), "t1": round(c + 0.05, 3), "label": "spike", "channel": "T3"})
                f = 3.5 - tau / (b - a)
                tau += 1.0 / f
            ev.append({"t0": 30.0, "t1": 30.0, "label": "photic on", "channel": None})
            ev.sort(key=lambda x: x["t0"])
            for x in ev:
                if x.get("channel") is None:
                    x.pop("channel", None)
            out.append({"id": "events", "name": "Events", "kind": "events", "source": "synthetic",
                        "labels": sorted({x["label"] for x in ev}), "items": ev})
            n = int(self.duration_s // 30)
            st = ["W" if (i < 8 or i % 5) else "N1" for i in range(n)]
            out.append(_stage_track([(i * 30.0, (i + 1) * 30.0, s) for i, s in enumerate(st)]))
            votes = []
            for t0 in (60.0, 150.0, 250.0, a + 5.0, a + 25.0, min(self.duration_s - 10, b + 60.0)):
                inside = a <= t0 < b
                v = [10, 1, 0, 2, 0, 1] if inside else [0, int(6 * _h(rid, t0)), 0, 2, 1, 8]
                labels = ["seizure", "LPD", "GPD", "LRDA", "GRDA", "other"]
                votes.append({"t0": t0, "t1": t0 + 10.0, "label": labels[int(np.argmax(v))], "votes": v})
            out.append({"id": "votes", "name": "Expert votes", "kind": "votes", "source": "synthetic",
                        "labels": ["seizure", "LPD", "GPD", "LRDA", "GRDA", "other"], "items": votes})
        else:
            spans = []
            for i, s in enumerate(self.stages):
                lab = STAGE_LABELS[s]
                if spans and spans[-1][2] == lab:
                    spans[-1][1] = (i + 1) * 30.0
                else:
                    spans.append([i * 30.0, (i + 1) * 30.0, lab])
            out.append(_stage_track([tuple(s) for s in spans]))
            ev = [{"t0": 0.0, "t1": 0.0, "label": "Lights off"},
                  {"t0": self.duration_s - 60.0, "t1": self.duration_s - 60.0, "label": "Lights on"}]
            for i in range(1, len(self.stages)):
                if self.stages[i] == 0 and self.stages[i - 1] != 0:
                    ev.append({"t0": i * 30.0 - 6.0, "t1": i * 30.0 + 6.0, "label": "arousal", "channel": "C3"})
            ev.sort(key=lambda x: x["t0"])
            out.append({"id": "events", "name": "Events", "kind": "events", "source": "synthetic",
                        "labels": sorted({x["label"] for x in ev}), "items": ev})
        return out


def _stage_track(spans: list) -> dict:
    return {"id": "stages", "name": "Sleep stage", "kind": "stages", "source": "synthetic", "labels": STAGE_LABELS,
            "items": [{"t0": a, "t1": b, "label": s} for a, b, s in spans]}


class SyntheticSource(DatasetSource):
    def __init__(self, entry: dict):
        super().__init__(entry)

    def _list_items(self) -> list:
        return [item(rid, spec["duration"], True, group="synthetic") for rid, spec in RECORDINGS.items()]

    def open(self, rid: str) -> Recording:
        if rid not in RECORDINGS:
            raise NotFound(f"recording {rid} not found in dataset {self.id}")
        return SyntheticRecording(self, rid)

    def status(self) -> tuple:
        return "ok", ""


ENTRY = {"id": "synthetic", "name": "Synthetic (built in)", "format": "synthetic", "annotations": ["synthetic"],
         "line_freq": 60.0}
