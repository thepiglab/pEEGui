"""Quantitative EEG ("clinical measures") of a span or per epoch, following the definitions of the lab's alpha/delta
analysis tool (its spectra, regions and reported values), restated in full below.

Per electrode on the common average reference, unfiltered: Welch's method with Hann-windowed 2 s segments
overlapping by half, mean removed per segment, one-sided PSD in uV^2/Hz. Band power = sum(PSD) * df over the band's
bins, in uV^2, bands delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-45 Hz (lower edge included, upper
excluded). An electrode's segment is left out when its peak-to-peak is above 1000 uV, its standard deviation is below
0.5 uV, or it holds a non-finite sample. An electrode's band power is the mean over its clean segments; a group's is
the mean over its electrodes, missing when any of them is absent or has no clean segment. ADR = alpha / delta,
theta/beta = theta / beta, slow/fast = (delta + theta) / (alpha + beta). Asymmetry index (L - R) / (L + R) of ADR
(negative = lower ADR, more slowing, on the left). pdBSI (van Putten 2007) = mean over homologous pairs and the
1-25 Hz bins (25 excluded) of |(R - L) / (R + L)| of the mean PSDs, over the terms that are finite.

Only numpy: this module runs in the remote worker too.
"""

from __future__ import annotations

import math
import re
import warnings

import numpy as np

from .montage import EARS, TEN_TWENTY, apply

BANDS = (("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0),
         ("gamma", 30.0, 45.0))
SEGMENT_S = 2.0
PP_MAX_UV = 1000.0
FLAT_UV = 0.5
BSI_HZ = (1.0, 25.0)
SPECTRUM_HZ = (1.0, 45.0)  # measures spectrum, both ends included
TREND_SPEC_HZ = (1.0, 30.0)  # trends spectrogram, both ends included
SEF_HZ = (1.0, 30.0)  # spectral edge: power of the bins with 1 <= f < 30
SEF_FRACTION = 0.95
PEAK_HZ = (4.0, 13.0)
PEAK_BASE_HZ = (3.0, 20.0)
PEAK_MIN_RATIO = 2.0
MIN_FS = 2 * BANDS[-1][2]
MAX_SEGMENTS = 120  # measures samples at most this many segments of a span
EPOCH_S = 60.0
EPOCH_RANGE_S = (2.0, 600.0)
MAX_EPOCHS = 240
MAX_VALUES = 1 << 26  # trends: recorded channels x samples read per request
BLOCK_VALUES = 1 << 20  # samples x channels per read / per FFT batch
SUPP_WINDOW_S = 0.5
SUPP_PP_UV = 10.0

PAIRS = (("FP1", "FP2"), ("F7", "F8"), ("F3", "F4"), ("T3", "T4"), ("C3", "C4"), ("T5", "T6"), ("P3", "P4"),
         ("O1", "O2"))
LEFT = tuple(a for a, _ in PAIRS)
RIGHT = tuple(b for _, b in PAIRS)
MIDLINE = ("FZ", "CZ", "PZ")
MIN_GLOBAL = 10  # 10-20 electrodes needed for a whole-head value
POSTERIOR = ("O1", "O2")
REGIONS = (("frontal_L", "Frontal", "L", ("FP1", "F3", "F7")), ("frontal_R", "Frontal", "R", ("FP2", "F4", "F8")),
           ("central_L", "Central", "L", ("C3",)), ("central_R", "Central", "R", ("C4",)),
           ("temporal_L", "Temporal", "L", ("T3", "T5")), ("temporal_R", "Temporal", "R", ("T4", "T6")),
           ("parietal_L", "Parietal", "L", ("P3",)), ("parietal_R", "Parietal", "R", ("P4",)),
           ("occipital_L", "Occipital", "L", ("O1",)), ("occipital_R", "Occipital", "R", ("O2",)),
           ("midline", "Midline", "M", ("FZ", "CZ", "PZ")))
TERRITORIES = (("ACA_L", "ACA", "L", ("FP1", "F3")), ("ACA_R", "ACA", "R", ("FP2", "F4")),
               ("ACA_mid", "ACA", "M", ("FZ", "CZ")), ("MCA_L", "MCA", "L", ("F7", "T3", "C3", "P3")),
               ("MCA_R", "MCA", "R", ("F8", "T4", "C4", "P4")), ("PCA_L", "PCA", "L", ("T5", "O1")),
               ("PCA_R", "PCA", "R", ("T6", "O2")))
TERRITORY_PAIRS = (("ACA", "ACA_L", "ACA_R"), ("MCA", "MCA_L", "MCA_R"), ("PCA", "PCA_L", "PCA_R"))
_TERR = {t[0]: t[3] for t in TERRITORIES}


def side(name: str) -> str:
    """'L' for an odd electrode number, 'R' for even, 'M' for a trailing Z (or no number)."""
    if name.endswith("Z"):
        return "M"
    d = re.findall(r"\d+", name)
    if not d:
        return "M"
    return "L" if int(d[-1]) % 2 else "R"


def _sentence(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    s = s[0].upper() + s[1:]
    return s if s.endswith(".") else s + "."


def _r(x):
    """JSON-ready copy: floats to 4 significant digits, non-finite to None, arrays to lists."""
    if isinstance(x, np.ndarray):
        return _r(x.item()) if x.ndim == 0 else [_r(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [_r(v) for v in x]
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return float(f"{x:.4g}") if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def _first(f: np.ndarray, v: float) -> int:
    i = np.flatnonzero(f >= v)
    return int(i[0]) if len(i) else len(f)


class Welch:
    """Segment length, window, PSD scale and band bins for sampling rate `fs` (bins up to 45 Hz are kept)."""

    def __init__(self, fs: float):
        self.fs = float(fs)
        self.n = n = int(round(SEGMENT_S * fs))
        self.hop = max(1, n // 2)
        self.df = self.fs / n
        f = np.arange(n // 2 + 1) * self.df
        self.K = int(np.count_nonzero(f <= SPECTRUM_HZ[1] + 1e-9))
        self.freqs = f[: self.K]
        self.window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
        u = float((self.window ** 2).sum())
        scale = np.full(n // 2 + 1, 2.0 / (self.fs * u))
        scale[0] = 1.0 / (self.fs * u)
        if n % 2 == 0:
            scale[n // 2] = 1.0 / (self.fs * u)
        self.scale = scale[: self.K]
        self.bands = [(_first(f, lo), min(_first(f, hi), self.K)) for _, lo, hi in BANDS]
        self.bsi = (self.freqs >= BSI_HZ[0]) & (self.freqs < BSI_HZ[1])

    def mask(self, lo: float, hi: float, hi_included: bool = True) -> np.ndarray:
        f = self.freqs
        return (f >= lo - 1e-9) & ((f <= hi + 1e-9) if hi_included else (f < hi))

    def psd(self, seg: np.ndarray) -> tuple:
        """seg [E, S, n] uV -> (PSD [E, S, K] uV^2/Hz, clean [E, S] bool by the artefact rule)."""
        seg = seg.astype(np.float64)
        ok = np.isfinite(seg)
        finite = ok.all(axis=-1)
        if not finite.all():
            seg = np.where(ok, seg, 0.0)
        ptp = seg.max(axis=-1) - seg.min(axis=-1)
        d = seg - seg.mean(axis=-1, keepdims=True)
        sd = np.sqrt((d * d).mean(axis=-1))
        clean = finite & (ptp <= PP_MAX_UV) & (sd >= FLAT_UV)
        x = np.fft.rfft(d * self.window, axis=-1)[..., : self.K]
        return (x.real ** 2 + x.imag ** 2) * self.scale, clean

    def accumulate(self, y: np.ndarray, starts: np.ndarray, psd_sum: np.ndarray, count: np.ndarray) -> None:
        """Adds the PSDs of the clean segments of y [E, L] that start at `starts` (indices into y) to psd_sum [E, K]
        and their number to count [E]."""
        if len(starts) == 0:
            return
        batch = max(1, BLOCK_VALUES // max(1, y.shape[0] * self.n))
        ar = np.arange(self.n)
        for b in range(0, len(starts), batch):
            st = np.asarray(starts[b: b + batch])
            p, c = self.psd(y[:, st[:, None] + ar[None, :]])
            psd_sum += np.einsum("esk,es->ek", p, c.astype(np.float64))
            count += c.sum(axis=1)


class Plan:
    """The scalp electrodes of a recording's `avg` montage and how to read them."""

    def __init__(self, rec, m):
        self.rec = rec
        self.why = ""
        if not m.available:
            self.why = _sentence(m.why or "the recording has no common average reference")
        elif rec.fs < MIN_FS:
            self.why = f"The sampling rate ({rec.fs:g} Hz) is below {MIN_FS:g} Hz, too low for the 30-45 Hz band."
        rows = [i for i, c in enumerate(m.channels) if c["kind"] == "eeg" and c["group"] == 0
                and c["name"] not in EARS] if m.available else []
        self.names = [m.channels[i]["name"] for i in rows]
        self.available = not self.why and bool(rows)
        if not self.why and not rows:
            self.why = "The recording has no scalp electrodes on the common average."
        sub = m.matrix[rows] if rows else np.zeros((0, len(rec.labels)), np.float32)
        self.inputs = np.flatnonzero(np.any(sub != 0, axis=0)) if sub.size else np.zeros(0, np.int64)
        self.matrix = np.ascontiguousarray(sub[:, self.inputs])
        self.pos = {nm: i for i, nm in enumerate(self.names)}
        self.ten_twenty = [self.pos[e] for e in TEN_TWENTY if e in self.pos]

    def idx(self, names) -> list:
        """Electrode indices, -1 for the ones the recording lacks."""
        return [self.pos.get(e, -1) for e in names]

    def read(self, s0: int, s1: int) -> np.ndarray:
        """float32 [E, s1 - s0] uV of the scalp electrodes on the average reference (NaN outside the recording)."""
        x = self.rec.read_samples(s0, s1, self.inputs)
        return apply(self.matrix, x)


# ---- quantities from mean PSDs [..., E, K] ----

def band_power(w: Welch, psd: np.ndarray) -> np.ndarray:
    """[..., E, K] uV^2/Hz -> [..., E, 5] uV^2."""
    return np.stack([psd[..., a:b].sum(axis=-1) * w.df for a, b in w.bands], axis=-1)


def group(bp: np.ndarray, idx: list) -> np.ndarray:
    """Mean band power [..., 5] over electrodes `idx`, NaN when one is absent (-1) or has no clean segment."""
    if not idx or min(idx) < 0:
        return np.full(bp.shape[:-2] + (bp.shape[-1],), np.nan)
    return bp[..., idx, :].mean(axis=-2)


def whole_head(bp: np.ndarray, pl) -> np.ndarray:
    """Mean band power [..., 5] over the 10-20 electrodes the recording has. The lab's alpha/delta tool only meets
    recordings with all 19; here a recording that lacks some (a bipolar one without a midline link, say) still gets a
    whole-head value from the rest, as long as at least MIN_GLOBAL are there and each has a clean segment."""
    idx = pl.ten_twenty
    return group(bp, idx if len(idx) >= MIN_GLOBAL else [])


def ratios(p: np.ndarray) -> dict:
    """Band powers [..., 5] -> rel shares of the 1-45 Hz total, adr, theta_beta, slow_fast."""
    d, t, a, b = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    return {"rel": p / p.sum(axis=-1, keepdims=True), "adr": a / d, "theta_beta": t / b,
            "slow_fast": (d + t) / (a + b)}


def asym(left, right):
    """(L - R) / (L + R)."""
    return (left - right) / (left + right)


def curve(psd: np.ndarray, idx: list) -> np.ndarray:
    """Mean PSD [..., K] over the electrodes of `idx` that are present and have a clean segment (NaN if none)."""
    idx = [i for i in idx if i >= 0]
    if not idx:
        return np.full(psd.shape[:-2] + (psd.shape[-1],), np.nan)
    return np.nanmean(psd[..., idx, :], axis=-2)


def pdbsi(w: Welch, psd: np.ndarray, pairs: list) -> np.ndarray:
    """Mean over the (left, right) index pairs and 1-25 Hz bins of |(R - L) / (R + L)|, finite terms only."""
    pairs = [(a, b) for a, b in pairs if a >= 0 and b >= 0]
    if not pairs:
        return np.full(psd.shape[:-2], np.nan)
    pl = psd[..., [a for a, _ in pairs], :][..., w.bsi]
    pr = psd[..., [b for _, b in pairs], :][..., w.bsi]
    d = np.abs((pr - pl) / (pr + pl))
    d = d.reshape(d.shape[:-2] + (-1,))
    return np.nanmean(np.where(np.isfinite(d), d, np.nan), axis=-1)


def sef95(w: Welch, c: np.ndarray) -> np.ndarray:
    """Frequency [...] of the first bin at which the cumulative 1-30 Hz power reaches 95 % of the total."""
    m = w.mask(*SEF_HZ, hi_included=False)
    f = w.freqs[m]
    cs = np.cumsum(c[..., m], axis=-1)
    tot = cs[..., -1:]
    k = np.argmax(cs >= SEF_FRACTION * tot, axis=-1)
    out = f[k].astype(np.float64)
    return np.where(np.isfinite(tot[..., 0]) & (tot[..., 0] > 0), out, np.nan)


def peak(w: Welch, c: np.ndarray) -> float:
    """Frequency of the largest PSD value in 4-13 Hz of curve [K], when it is at least 2x the median over 3-20 Hz."""
    m = w.mask(*PEAK_HZ)
    base = c[w.mask(*PEAK_BASE_HZ)]
    v = c[m]
    if not np.isfinite(v).all() or not np.isfinite(base).all():
        return float("nan")
    k = int(np.argmax(v))
    return float(w.freqs[m][k]) if v[k] >= PEAK_MIN_RATIO * float(np.median(base)) else float("nan")


def _block(bp: np.ndarray) -> dict:
    """power, rel, adr, theta_beta, slow_fast of group band powers [5]."""
    return {"power": bp, **ratios(bp)}


# ---- operations ----

def _unavailable(why: str) -> dict:
    return {"available": False, "why": why}


def _runs(starts: np.ndarray, n: int, max_len: int):
    """Groups sorted segment starts into reads: (a, b, starts relative to a), contiguous and at most max_len long."""
    i = 0
    while i < len(starts):
        j = i + 1
        while j < len(starts) and starts[j] - starts[j - 1] <= n and starts[j] + n - starts[i] <= max_len:
            j += 1
        a = int(starts[i])
        yield a, int(starts[j - 1]) + n, starts[i:j] - a
        i = j


def measures(rec, m, t0: float, t1: float) -> dict:
    """Measures over the span [t0, t1) s (API.md, /api/measures) of recording `rec` with `avg` montage `m`."""
    pl = Plan(rec, m)
    if not pl.available:
        return _unavailable(pl.why)
    w = Welch(rec.fs)
    fs, dur = rec.fs, rec.duration_s
    t0, t1 = max(0.0, t0), min(dur, t1)
    if t1 - t0 < SEGMENT_S:
        c = (t0 + t1) / 2 if t1 > t0 else min(max(t0, 0.0), dur)
        t0, t1 = c - SEGMENT_S / 2, c + SEGMENT_S / 2
        if t0 < 0:
            t0, t1 = 0.0, min(dur, SEGMENT_S)
        elif t1 > dur:
            t0, t1 = max(0.0, dur - SEGMENT_S), dur
    s0 = int(math.ceil(t0 * fs - 1e-9))
    s1 = min(rec.n_samples, int(math.ceil(t1 * fs - 1e-9)))
    total = (s1 - s0 - w.n) // w.hop + 1 if s1 - s0 >= w.n else 0
    sampled = total > MAX_SEGMENTS
    if sampled:
        starts = s0 + w.hop * np.round(np.linspace(0, total - 1, MAX_SEGMENTS)).astype(np.int64)
    else:
        starts = s0 + w.hop * np.arange(total, dtype=np.int64)
    E = len(pl.names)
    psd_sum, count = np.zeros((E, w.K)), np.zeros(E, np.int64)
    max_len = max(w.n, BLOCK_VALUES // max(1, len(pl.inputs)))
    for a, b, local in _runs(starts, w.n, max_len):
        w.accumulate(pl.read(a, b), local, psd_sum, count)
    segments = len(starts)
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        psd = np.where(count[:, None] > 0, psd_sum / np.maximum(count, 1)[:, None], np.nan)
        out = _measures_from(pl, w, psd, count, segments)
    out.update({"t0": round(s0 / fs, 6), "t1": round(s1 / fs, 6), "segment_s": SEGMENT_S, "segments": segments,
                "sampled": bool(sampled)})
    return _r(out)


def _measures_from(pl: Plan, w: Welch, psd: np.ndarray, count: np.ndarray, segments: int) -> dict:
    bp = band_power(w, psd)
    rt = ratios(bp)
    electrodes = []
    for i, nm in enumerate(pl.names):
        ok = count[i] > 0
        electrodes.append({"name": nm, "side": side(nm), "power": bp[i] if ok else None,
                           "rel": rt["rel"][i] if ok else None, "adr": rt["adr"][i], "theta_beta": rt["theta_beta"][i],
                           "slow_fast": rt["slow_fast"][i], "clean": count[i] / segments if segments else 0.0})

    def grp(names):
        return group(bp, pl.idx(names))

    def adr(names):
        g = grp(names)
        return g[2] / g[0]
    regions = [{"id": i, "label": lab, "side": s, "electrodes": list(es), "power": _none(grp(es)), "adr": adr(es)}
               for i, lab, s, es in REGIONS]
    territories = [{"id": i, "label": lab, "side": s, "electrodes": list(es), "power": _none(grp(es)),
                    "adr": adr(es)} for i, lab, s, es in TERRITORIES]
    glob = _block(whole_head(bp, pl))
    hemis = {"L": _block(grp(LEFT)), "R": _block(grp(RIGHT))}
    for h in [glob, *hemis.values()]:
        h["power"], h["rel"] = _none(h["power"]), _none(h["rel"])
    pair_idx = [(pl.pos.get(a, -1), pl.pos.get(b, -1)) for a, b in PAIRS]
    e_adr = rt["adr"]
    pairs = [{"l": a, "r": b, "ai_adr": asym(e_adr[i], e_adr[j]) if i >= 0 and j >= 0 else None}
             for (a, b), (i, j) in zip(PAIRS, pair_idx)]
    terr_ai = [{"id": t, "ai_adr": asym(adr(_TERR[lt]), adr(_TERR[rt_]))} for t, lt, rt_ in TERRITORY_PAIRS]
    bsi = {"all": pdbsi(w, psd, pair_idx)}
    for t, lt, rt_ in TERRITORY_PAIRS:
        bsi[t] = pdbsi(w, psd, list(zip(pl.idx(_TERR[lt]), pl.idx(_TERR[rt_]))))
    spec_mask = w.mask(*SPECTRUM_HZ)
    curves = {"left": curve(psd, pl.idx(LEFT)), "right": curve(psd, pl.idx(RIGHT)),
              "midline": curve(psd, pl.idx(MIDLINE)), "posterior": curve(psd, pl.idx(POSTERIOR))}
    whole = curve(psd, pl.ten_twenty)
    hg = [hemis["L"]["adr"], hemis["R"]["adr"]]
    return {
        "available": True, "why": "", "n_reference": len(pl.names),
        "bands": [{"id": b, "lo": lo, "hi": hi} for b, lo, hi in BANDS],
        "electrodes": electrodes, "regions": regions, "territories": territories, "global": glob,
        "global_electrodes": len(pl.ten_twenty),
        "hemispheres": hemis,
        "asymmetry": {"pairs": pairs, "territories": terr_ai, "hemisphere_ai_adr": asym(hg[0], hg[1]),
                      "pdbsi": bsi},
        "spectrum": {"freqs": w.freqs[spec_mask], **{k: _none(v[spec_mask]) for k, v in curves.items()}},
        "peak": {"posterior_hz": peak(w, curves["posterior"]), "left_hz": peak(w, curves["left"]),
                 "right_hz": peak(w, curves["right"])},
        "sef95": {"left": sef95(w, curves["left"]), "right": sef95(w, curves["right"]), "global": sef95(w, whole)},
    }


def _none(v: np.ndarray):
    """The array, or None when none of it is finite."""
    return v if np.isfinite(v).any() else None


def epoch_count(rec, epoch: float) -> tuple:
    """(samples per epoch, number of epochs) for epoch length `epoch` s."""
    el = max(1, int(round(epoch * rec.fs)))
    return el, -(-rec.n_samples // el)


def max_epochs(pl: Plan, el: int) -> int:
    """Most epochs one trends request may cover (240, and at most 2^26 channel samples read)."""
    return max(1, min(MAX_EPOCHS, MAX_VALUES // max(1, len(pl.inputs) * el)))


def suppression_windows(y: np.ndarray, starts: np.ndarray, wl: int) -> tuple:
    """(suppressed, valid) window counts [E] of y [E, L] for windows of wl samples at `starts`: the linear trend of
    each window is removed and a window is suppressed when its peak-to-peak is below 10 uV; windows with a
    non-finite sample are not counted."""
    E = y.shape[0]
    if len(starts) == 0 or E == 0:
        return np.zeros(E, np.int64), np.zeros(E, np.int64)
    x = y[:, np.asarray(starts)[:, None] + np.arange(wl)[None, :]].astype(np.float64)  # [E, M, wl]
    finite = np.isfinite(x).all(axis=-1)
    x = np.where(np.isfinite(x), x, 0.0)
    t = np.arange(wl) - (wl - 1) / 2.0
    xm = x - x.mean(axis=-1, keepdims=True)
    tt = float((t * t).sum()) or 1.0
    res = xm - (xm @ t / tt)[..., None] * t
    sup = (res.max(axis=-1) - res.min(axis=-1)) < SUPP_PP_UV
    return (sup & finite).sum(axis=1), finite.sum(axis=1)


def trends(rec, m, epoch: float, e0: int, e1: int) -> dict:
    """Per-epoch measures for epochs [e0, e1) of `epoch` s (API.md, /api/trends); arguments already validated.

    A segment (on the hop grid from the recording's start, ending inside it) belongs to the epoch its start falls
    in. Suppression: per 10-20 electrode the epoch is cut into consecutive 0.5 s windows from its start, each
    window's linear trend is removed and the window is suppressed when its peak-to-peak is below 10 uV (windows with
    a non-finite sample are not counted); electrodes whose whole epoch has a standard deviation below 0.5 uV
    (disconnected) are left out; the epoch's value is the median over electrodes of the suppressed fraction.
    Signal is read in blocks of about 2^20 values."""
    pl = Plan(rec, m)
    el, n_ep = epoch_count(rec, epoch)
    if not pl.available:
        return _unavailable(pl.why)
    w = Welch(rec.fs)
    N = rec.n_samples
    P, E = e1 - e0, len(pl.names)
    psd_sum, count = np.zeros((P, E, w.K)), np.zeros((P, E), np.int64)
    segs = np.zeros(P, np.int64)
    supp = np.full(P, np.nan)
    sub = pl.ten_twenty
    wl = max(2, int(round(SUPP_WINDOW_S * rec.fs)))
    block = max(4 * w.n, BLOCK_VALUES // max(1, len(pl.inputs)))
    for p, e in enumerate(range(e0, e1)):
        a_e, b_e = e * el, min(N, (e + 1) * el)
        j0 = -(-a_e // w.hop)
        starts = w.hop * np.arange(j0, max(j0, -(-b_e // w.hop)), dtype=np.int64)
        starts = starts[starts + w.n <= N]
        segs[p] = len(starts)
        wins = a_e + wl * np.arange((b_e - a_e) // wl, dtype=np.int64)
        n_sup, n_win = np.zeros(len(sub), np.int64), np.zeros(len(sub), np.int64)
        s1 = np.zeros(len(sub))
        s2 = np.zeros(len(sub))
        sc = np.zeros(len(sub))
        for a in range(a_e, b_e, block):
            b = min(b_e, a + block)
            y = pl.read(a, min(N, b + w.n))
            st = starts[(starts >= a) & (starts < b)]
            w.accumulate(y, st - a, psd_sum[p], count[p])
            if sub:
                ys = y[sub]
                ws = wins[(wins >= a) & (wins < b)]
                k_sup, k_win = suppression_windows(ys, ws - a, wl)
                n_sup += k_sup
                n_win += k_win
                body = ys[:, : b - a].astype(np.float64)
                ok = np.isfinite(body)
                body = np.where(ok, body, 0.0)
                s1 += body.sum(axis=1)
                s2 += (body * body).sum(axis=1)
                sc += ok.sum(axis=1)
        if sub:
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = s1 / sc
                sd = np.sqrt(np.maximum(s2 / sc - mean * mean, 0.0))
                frac = n_sup / n_win
            keep = (sc > 1) & (sd >= FLAT_UV) & (n_win > 0)
            if keep.any():
                supp[p] = float(np.median(frac[keep]))
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        psd = np.where(count[..., None] > 0, psd_sum / np.maximum(count, 1)[..., None], np.nan)
        out = _trends_from(pl, w, psd, count, segs)
    out["suppression"] = supp
    out.update({"available": True, "why": "", "epoch_s": float(epoch), "n_epochs": int(n_ep), "e0": int(e0),
                "e1": int(e1), "segment_s": SEGMENT_S, "t": [round(e * el / rec.fs, 6) for e in range(e0, e1)]})
    return _r(out)


def _trends_from(pl: Plan, w: Welch, psd: np.ndarray, count: np.ndarray, segs: np.ndarray) -> dict:
    bp = band_power(w, psd)  # [P, E, 5]
    gl, hl, hr = whole_head(bp, pl), group(bp, pl.idx(LEFT)), group(bp, pl.idx(RIGHT))
    sub = pl.ten_twenty
    clean = (count[:, sub].mean(axis=1) / segs if sub else np.full(len(segs), np.nan))
    clean = np.where(segs > 0, clean, np.nan)
    adr_t = {}
    for t, _, _, es in TERRITORIES:
        if t.endswith("_mid"):
            continue
        g = group(bp, pl.idx(es))
        adr_t[t] = g[..., 2] / g[..., 0]
    a_l, a_r = hl[..., 2] / hl[..., 0], hr[..., 2] / hr[..., 0]
    rel = gl / gl.sum(axis=-1, keepdims=True)
    cl, cr = curve(psd, pl.idx(LEFT)), curve(psd, pl.idx(RIGHT))
    m = w.mask(*TREND_SPEC_HZ)
    return {
        "clean": clean,
        "adr": {"global": gl[..., 2] / gl[..., 0], "L": a_l, "R": a_r},
        "adr_territory": adr_t,
        "ai_adr": asym(a_l, a_r),
        "pdbsi": pdbsi(w, psd, [(pl.pos.get(a, -1), pl.pos.get(b, -1)) for a, b in PAIRS]),
        "rel": {b[0]: rel[..., k] for k, b in enumerate(BANDS)},
        "sef95": {"L": sef95(w, cl), "R": sef95(w, cr)},
        "power": {"L": hl.sum(axis=-1), "R": hr.sum(axis=-1)},
        "spec": {"freqs": w.freqs[m], "L": [_none(v) for v in cl[:, m]], "R": [_none(v) for v in cr[:, m]]},
    }


__all__ = ["BANDS", "Plan", "Welch", "measures", "trends", "epoch_count", "max_epochs", "side"]
