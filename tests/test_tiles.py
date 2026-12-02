"""Tile layout, level/index arithmetic and seams (eegview/tiles.py), on the synthetic dataset."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eegview import dsp, montage, tiles  # noqa: E402
from eegview.service import Service  # noqa: E402
from eegview.synthetic import ENTRY, SyntheticSource  # noqa: E402


@pytest.fixture(scope="module")
def rec():
    return SyntheticSource(ENTRY).open("routine_10min")


def test_level_index_arithmetic():
    assert tiles.tile_span(0, 0) == (0, 1024)
    assert tiles.tile_span(3, 2) == (2 * 1024 * 8, 3 * 1024 * 8)
    assert tiles.max_level(1024) == 0 and tiles.max_level(1025) == 1 and tiles.max_level(3600 * 256) == 10


def test_header_and_body_layout(rec):
    s = Service()
    h, body = s.handle("tile", ENTRY, {"rec": "routine_10min", "montage": "banana", "level": 2, "index": 1,
                                       "hp": "0.5", "lp": "70", "notch": "60"})
    (n,) = struct.unpack_from("<I", body, 0)
    off = 4 + n
    assert off % 4 == 0 or body[off: off + (-off % 4)] == b"\x00" * (-off % 4)
    start = off + (-off % 4)
    assert start % 4 == 0
    hh, data = tiles.decode(body)
    assert hh == h
    assert set(hh) == {"level", "index", "t0", "dt", "bins", "channels", "minmax", "valid_bins"}
    assert hh["t0"] == pytest.approx(1 * 1024 * 4 / 256) and hh["dt"] == pytest.approx(4 / 256)
    assert hh["minmax"] is True and data.shape == (hh["channels"], 1024, 2)
    assert len(body) == start + hh["channels"] * 1024 * 2 * 4
    assert (data[..., 0] <= data[..., 1]).all()
    h0, body0 = s.handle("tile", ENTRY, {"rec": "routine_10min", "montage": "raw", "level": 0, "index": 0})
    assert h0["minmax"] is False and tiles.decode(body0)[1].shape == (h0["channels"], 1024)


def test_valid_bins_and_nan_past_end(rec):
    m = montage.build(rec.labels, rec.kinds, "raw", rec.units)
    last = (rec.n_samples - 1) // 1024
    h, d = tiles.compute(rec, m, 0, last)
    v = rec.n_samples - last * 1024
    assert h["valid_bins"] == v and np.isfinite(d[:, :v]).all() and np.isnan(d[:, v:]).all()
    h, d = tiles.compute(rec, m, 0, last + 5)
    assert h["valid_bins"] == 0 and np.isnan(d).all()
    ml = tiles.max_level(rec.n_samples)
    h, d = tiles.compute(rec, m, ml, 0)
    assert h["valid_bins"] == -(-rec.n_samples // (1 << ml))


def test_tile_seams_match_whole_span(rec):
    m = montage.build(rec.labels, rec.kinds, "avg", rec.units)
    i = 40
    a = tiles.compute(rec, m, 0, i, 0.5, 40.0, 60.0)[1]
    b = tiles.compute(rec, m, 0, i + 1, 0.5, 40.0, 60.0)[1]
    joined = np.concatenate([a, b], axis=1)
    x = montage.apply(m.matrix, rec.read_samples(0, rec.n_samples))
    whole = dsp.filter_array(x, rec.fs, 0.5, 40.0, 60.0)[:, i * 1024:(i + 2) * 1024]
    assert np.max(np.abs(joined - whole)) < 1e-3 * np.std(whole)


def test_minmax_tile_matches_level0(rec):
    m = montage.build(rec.labels, rec.kinds, "raw", rec.units)
    lo = np.concatenate([tiles.compute(rec, m, 0, k, 1.0)[1] for k in range(4)], axis=1)
    h, mm = tiles.compute(rec, m, 2, 0, 1.0)
    ref = dsp.minmax_bins(lo, 4)
    assert np.max(np.abs(mm - ref)) < 1e-2


def test_tile_cache_and_bad_args():
    s = Service()
    args = {"rec": "routine_10min", "montage": "raw", "level": 1, "index": 0}
    _, b1 = s.handle("tile", ENTRY, args)
    _, b2 = s.handle("tile", ENTRY, args)
    assert b1 is b2
    from eegview.errors import BadRequest
    for bad in ({"level": 99}, {"index": -1}, {"montage": "nope"}, {"level": "x"}):
        with pytest.raises(BadRequest):
            s.handle("tile", ENTRY, {**args, **bad})
    with pytest.raises(BadRequest):  # unavailable montage on the sleep recording
        s.handle("tile", ENTRY, {"rec": "overnight_8h", "montage": "banana", "level": 0, "index": 0})


def test_wire_form_round_trips_within_float16_precision():
    """The remote worker sends tiles as deflated float16; the local server must rebuild the same tile."""
    rng = np.random.default_rng(3)
    for level in (0, 3):
        shape = (5, tiles.TILE_BINS) if level == 0 else (5, tiles.TILE_BINS, 2)
        data = (rng.standard_normal(shape) * 80).astype(np.float32)
        data[0, :7] = 1e6  # beyond float16: clipped, not infinite
        data[2, -100:] = np.nan  # a gap past the end of the recording stays a gap
        header = {"level": level, "index": 4, "t0": 16.0, "dt": 2 ** level / 256.0, "bins": tiles.TILE_BINS,
                  "channels": 5, "minmax": level > 0, "valid_bins": tiles.TILE_BINS - 100}
        body = tiles.encode(header, data)
        wire = tiles.pack_wire(body)
        assert len(wire) < 0.55 * len(body)
        h2, d2 = tiles.decode(tiles.unpack_wire(dict(header, wire=tiles.WIRE), wire))
        assert h2 == header
        assert np.array_equal(np.isnan(d2), np.isnan(data))
        ok = ~np.isnan(data) & (np.abs(data) < 6e4)
        assert np.allclose(d2[ok], data[ok], rtol=1e-3, atol=1e-3)
        assert np.all(np.isfinite(d2[0, :7])) and np.all(np.abs(d2[0, :7] - tiles.F16_MAX) < 64)
