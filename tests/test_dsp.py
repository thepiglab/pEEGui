"""Filters, min/max decimation and robust scale (eegview/dsp.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eegview import dsp  # noqa: E402

FS = 256.0


def sine(f, n=FS * 60, fs=FS, phase=0.3):
    t = np.arange(int(n)) / fs
    return np.sin(2 * np.pi * f * t + phase)[None, :].astype(np.float32)


def amp(x):
    x = x[:, x.shape[1] // 4: 3 * x.shape[1] // 4]  # away from the reflected ends
    return float(np.sqrt(2 * np.mean(x.astype(np.float64) ** 2)))


@pytest.mark.parametrize("f", [3.0, 10.0, 25.0])
def test_passband_gain_is_one(f):
    y = dsp.filter_array(sine(f), FS, hp=0.5, lp=70.0, notch=60.0)
    d = (60.0 ** 2 - f ** 2) ** 2
    expect = 1 / (1 + (0.5 / f) ** 4) / (1 + (f / 70.0) ** 4) * d / (d + (dsp._B_NOTCH * f) ** 2)
    assert expect > 0.98 and amp(y) == pytest.approx(expect, abs=0.003)


def test_stopband_attenuation():
    assert amp(dsp.filter_array(sine(100.0), FS, lp=30.0)) < 0.01  # gain 1 / (1 + (100/30)^4)
    assert amp(dsp.filter_array(sine(0.05, n=FS * 600), FS, hp=1.0)) < 1e-3
    # -6 dB (gain 1/2) at the cut-off: forward-backward 2nd-order Butterworth
    assert amp(dsp.filter_array(sine(30.0), FS, lp=30.0)) == pytest.approx(0.5, abs=0.01)
    assert amp(dsp.filter_array(sine(1.0, n=FS * 120), FS, hp=1.0)) == pytest.approx(0.5, abs=0.01)


def test_notch_depth_and_width():
    assert amp(dsp.filter_array(sine(60.0), FS, notch=60.0)) < 0.01
    assert amp(dsp.filter_array(sine(120.0), FS, notch=60.0)) < 0.01  # harmonic below Nyquist
    g = dsp.gain(1 << 16, FS, notch=60.0)
    f = np.fft.rfftfreq(1 << 16, 1 / FS)
    at = lambda hz: g[np.argmin(np.abs(f - hz))]  # noqa: E731
    assert at(59.0) == pytest.approx(2 ** -0.5, abs=0.03) and at(61.0) == pytest.approx(2 ** -0.5, abs=0.03)
    assert at(55.0) > 0.95 and at(10.0) > 0.999


def test_zero_phase_on_impulse():
    x = np.zeros((1, 4096), np.float32)
    x[0, 2048] = 1.0
    y = dsp.filter_array(x, FS, hp=0.5, lp=30.0, notch=60.0)[0]
    assert int(np.argmax(y)) == 2048
    k = np.arange(1, 600)
    assert np.allclose(y[2048 + k], y[2048 - k], atol=1e-6)


def test_blockwise_equals_whole_span():
    rng = np.random.default_rng(0)
    n = 200_000
    t = np.arange(n) / FS
    # EEG-like: noise, a slow drift and a DC offset
    x = (10 * rng.standard_normal((3, n)) + 200 * np.sin(2 * np.pi * 0.02 * t) + 5000).astype(np.float32)
    for hp, lp, notch in ((0.5, 40.0, 60.0), (0.0, 30.0, 0.0), (0.0, 0.0, 60.0), (1.0, 0.0, 0.0)):
        whole = dsp.filter_array(x, FS, hp, lp, notch, block=1 << 20)
        blocks = dsp.filter_array(x, FS, hp, lp, notch, block=8192)
        # the padding (clamp(2 / hp, 1, 8) s, 1 s without a high-pass) truncates the filters' tails; with a
        # 200 uV drift that leaves seams of a few hundredths of a microvolt
        err = np.max(np.abs(whole - blocks))
        assert err < 5e-3 * np.std(whole - np.median(whole)) and err < 0.2
    # worst case, a random walk: still within 0.5 % of its spread
    w = np.cumsum(rng.standard_normal((2, n)), axis=1).astype(np.float32)
    whole = dsp.filter_array(w, FS, 0.5, 40.0, 60.0, block=1 << 20)
    blocks = dsp.filter_array(w, FS, 0.5, 40.0, 60.0, block=8192)
    assert np.max(np.abs(whole - blocks)) < 5e-3 * np.std(whole)


def test_nan_past_end_restored():
    x = sine(10.0, n=4096)
    x[:, 3000:] = np.nan
    y = dsp.filter_array(x, FS, hp=1.0)
    assert np.isnan(y[:, 3000:]).all() and np.isfinite(y[:, :3000]).all()


def test_fill_nan():
    x = np.array([[np.nan, 1, np.nan, 3, np.nan], [np.nan] * 5], np.float32)
    y, m = dsp.fill_nan(x)
    assert y.tolist() == [[1, 1, 1, 3, 3], [0, 0, 0, 0, 0]] and m.sum() == 8


def test_no_filters_is_identity():
    x = np.random.default_rng(1).standard_normal((2, 1000)).astype(np.float32)
    assert np.array_equal(dsp.filter_array(x, FS), x)
    assert dsp.active(FS, 0.5, 200.0, 150.0) == (0.5, 0.0, 0.0)  # above Nyquist -> off
    assert dsp.pad_seconds(0.5, 0, 0) == 4.0 and dsp.pad_seconds(0.1, 0, 0) == 8.0
    assert dsp.pad_seconds(5.0, 0, 0) == 1.0 and dsp.pad_seconds(0, 70, 0) == 1.0 and dsp.pad_seconds(0, 0, 0) == 0


def test_minmax_bins():
    x = np.array([[1, 5, -2, 3, np.nan, 7, np.nan, np.nan, 4]], np.float32)
    r = dsp.minmax_bins(x, 2)
    assert r.shape == (1, 5, 2)
    assert r[0, :3].tolist() == [[1, 5], [-2, 3], [7, 7]]
    assert np.isnan(r[0, 3]).all() and r[0, 4].tolist() == [4, 4]


def test_fast_len_and_robust_scale():
    for n in (1, 7, 17, 1000, 1025, 4097, 100_003):
        m = dsp.fast_len(n)
        assert m >= n and m < 2 * n + 2
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        assert k == 1 or m == n <= 16
    x = np.random.default_rng(0).standard_normal((1, 100_000)) * 10
    assert dsp.robust_scale(x)[0] == pytest.approx(19.6, rel=0.03)
