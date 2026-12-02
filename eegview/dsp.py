"""Zero-phase filtering in the frequency domain, min/max decimation and a robust amplitude (numpy only).

The filter multiplies the spectrum (numpy rfft) by a real, non-negative gain, so it never shifts phase:
- high-pass / low-pass: |H|^2 of a 2nd-order Butterworth, i.e. what running that filter forward and backward
  (filtfilt) does to the magnitude: 1 / (1 + (fc / f)^4) and 1 / (1 + (f / fc)^4); -6 dB at fc.
- notch at the mains frequency and each harmonic below Nyquist: the magnitude of a 2nd-order notch,
  (f0^2 - f^2)^2 / ((f0^2 - f^2)^2 + (b f)^2), with b set so the gain is -3 dB 1 Hz either side of f0 (2 Hz wide).

Long spans are processed in blocks with padding taken from the real neighbouring samples where the recording has
them and reflected at its ends, so a block's result matches the whole-span result.
"""

from __future__ import annotations

import math
from typing import Callable, Iterator

import numpy as np

NOTCH_WIDTH_HZ = 2.0
_B_NOTCH = NOTCH_WIDTH_HZ * math.sqrt(math.sqrt(2.0) - 1.0)  # gain 1/sqrt(2) at f0 +- width/2
DEFAULT_BLOCK = 1 << 20
_GAIN_CACHE: dict = {}


def active(fs: float, hp: float, lp: float, notch: float) -> tuple[float, float, float]:
    """The filter settings that do something at this rate (0 = off)."""
    nyq = fs / 2.0
    hp = float(hp or 0.0)
    lp = float(lp or 0.0)
    notch = float(notch or 0.0)
    hp = hp if 0 < hp < nyq else 0.0
    lp = lp if 0 < lp < nyq else 0.0
    notch = notch if 0 < notch < nyq else 0.0
    return hp, lp, notch


def pad_seconds(hp: float, lp: float, notch: float) -> float:
    """Context each side of a block: clamp(2 / hp, 1, 8) s with a high-pass, 1 s for the other filters, else 0."""
    if hp and hp > 0:
        return min(8.0, max(1.0, 2.0 / hp))
    if (lp and lp > 0) or (notch and notch > 0):
        return 1.0
    return 0.0


def fast_len(n: int) -> int:
    """Smallest 2^a 3^b 5^c >= n (fast FFT sizes)."""
    if n <= 16:
        return max(1, n)
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            q = -(-n // p35)
            p2 = 1 << (q - 1).bit_length() if q > 1 else 1
            v = p2 * p35
            if v < best:
                best = v
            p35 *= 3
        p5 *= 5
    return best


def gain(nfft: int, fs: float, hp: float = 0.0, lp: float = 0.0, notch: float = 0.0) -> np.ndarray:
    """Real gain over the rfft bins of an nfft-point transform."""
    key = (nfft, float(fs), float(hp), float(lp), float(notch))
    g = _GAIN_CACHE.get(key)
    if g is not None:
        return g
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    g = np.ones_like(f)
    if hp > 0:
        with np.errstate(divide="ignore"):
            r = np.where(f > 0, hp / np.maximum(f, 1e-300), np.inf)
        g *= 1.0 / (1.0 + r ** 4)
        g[0] = 0.0
    if lp > 0:
        g *= 1.0 / (1.0 + (f / lp) ** 4)
    if notch > 0:
        k = 1
        while k * notch < fs / 2.0:
            f0 = k * notch
            d = (f0 * f0 - f * f) ** 2
            g *= d / (d + (_B_NOTCH * f) ** 2 + 1e-300)
            k += 1
    if len(_GAIN_CACHE) > 64:
        _GAIN_CACHE.clear()
    _GAIN_CACHE[key] = g
    return g


def fill_nan(x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """NaNs replaced by the nearest earlier valid sample of the row (or the first valid one, at the start); a row
    with no valid sample becomes 0. Returns (filled copy, NaN mask or None when there were none)."""
    mask = np.isnan(x)
    if not mask.any():
        return x, None
    y = np.array(x, dtype=np.float32, copy=True)
    n = y.shape[1]
    idx = np.where(~mask, np.arange(n)[None, :], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    rows = np.arange(y.shape[0])[:, None]
    first_valid = np.argmax(~mask, axis=1)
    any_valid = (~mask).any(axis=1)
    y = y[rows, idx]
    lead = mask & (np.arange(n)[None, :] < first_valid[:, None])
    if lead.any():
        y[lead] = np.broadcast_to(x[np.arange(x.shape[0]), first_valid][:, None], y.shape)[lead]
    y[~any_valid] = 0.0
    return y, mask


def fft_filter(x: np.ndarray, fs: float, hp: float = 0.0, lp: float = 0.0, notch: float = 0.0) -> np.ndarray:
    """Filter each row of x (no padding: the caller pads). float32 out.

    A least-squares line is taken out of each row first, so the transform's wrap-around does not see a jump between
    the row's ends (slow drift in DC-coupled recordings). With a high-pass the line stays out (a zero-phase high-pass
    of a straight line is zero); without one it is added back (low-pass and notch pass it unchanged)."""
    n = x.shape[-1]
    nfft = fast_len(n)
    g = gain(nfft, fs, hp, lp, notch)
    out = np.empty(x.shape, np.float32)
    t = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    tt = float((t * t).sum()) or 1.0
    rows = max(1, (1 << 22) // max(1, nfft))  # bound the complex spectrum held at once
    for r in range(0, x.shape[0], rows):
        xr = np.asarray(x[r:r + rows], np.float64)
        mean = xr.mean(axis=1, keepdims=True)
        slope = (xr @ t)[:, None] / tt
        line = mean + slope * t[None, :]
        spec = np.fft.rfft(xr - line, nfft, axis=-1)
        spec *= g
        y = np.fft.irfft(spec, nfft, axis=-1)[:, :n]
        out[r:r + rows] = y if hp > 0 else y + line
    return out


def _extend(x: np.ndarray, left: int, right: int) -> np.ndarray:
    if left <= 0 and right <= 0:
        return x
    mode = "reflect" if x.shape[1] >= 2 else "edge"
    return np.pad(x, ((0, 0), (max(0, left), max(0, right))), mode=mode)


def filter_blocks(read: Callable[[int, int], np.ndarray], a: int, b: int, n_total: int, fs: float,
                  hp: float = 0.0, lp: float = 0.0, notch: float = 0.0,
                  block: int = DEFAULT_BLOCK) -> Iterator[tuple[int, np.ndarray]]:
    """Filtered samples [a, b) of a recording of n_total samples, as (start, float32 [C, len]) blocks.

    `read(lo, hi)` returns samples [lo, hi) with 0 <= lo < hi <= n_total. Each block is read with padding from its
    real neighbours, reflected where the recording ends; NaNs are edge-extended for filtering and restored after."""
    hp, lp, notch = active(fs, hp, lp, notch)
    b = min(b, n_total)
    a = max(0, a)
    if b <= a:
        return
    on = hp > 0 or lp > 0 or notch > 0
    pad = int(math.ceil(pad_seconds(hp, lp, notch) * fs)) if on else 0
    for s in range(a, b, block):
        e = min(b, s + block)
        lo, hi = max(0, s - pad), min(n_total, e + pad)
        x = read(lo, hi)
        if not on:
            yield s, np.asarray(x, np.float32)
            continue
        x, mask = fill_nan(np.asarray(x, np.float32))
        x = _extend(x, pad - (s - lo), pad - (hi - e))
        y = fft_filter(x, fs, hp, lp, notch)[:, pad: pad + (e - s)]
        if mask is not None:
            m = mask[:, s - lo: s - lo + (e - s)]
            y[m] = np.nan
        yield s, y


def filter_array(x: np.ndarray, fs: float, hp: float = 0.0, lp: float = 0.0, notch: float = 0.0,
                 block: int = DEFAULT_BLOCK) -> np.ndarray:
    """Filter a whole [C, n] array, treating it as the entire recording (reflected at both ends)."""
    x = np.asarray(x, np.float32)
    n = x.shape[1]
    out = np.empty_like(x)
    for s, y in filter_blocks(lambda lo, hi: x[:, lo:hi], 0, n, n, fs, hp, lp, notch, block):
        out[:, s: s + y.shape[1]] = y
    return out


def minmax_bins(x: np.ndarray, factor: int) -> np.ndarray:
    """[C, n] -> [C, ceil(n / factor), 2] (min, max) of each run of `factor` samples, ignoring NaN (a bin of only
    NaN is NaN)."""
    c, n = x.shape
    nb = -(-n // factor)
    if nb * factor != n:
        x = np.concatenate([x, np.full((c, nb * factor - n), np.nan, x.dtype)], axis=1)
    r = x.reshape(c, nb, factor)
    out = np.empty((c, nb, 2), np.float32)
    out[..., 0] = np.fmin.reduce(r, axis=2)
    out[..., 1] = np.fmax.reduce(r, axis=2)
    return out


def robust_scale(x: np.ndarray) -> np.ndarray:
    """Per row: the 95th percentile of |x - median| over the finite samples (0 for a row without any)."""
    out = np.zeros(x.shape[0], np.float64)
    for i, row in enumerate(x):
        r = row[np.isfinite(row)]
        if r.size:
            out[i] = float(np.percentile(np.abs(r - np.median(r)), 95))
    return out
