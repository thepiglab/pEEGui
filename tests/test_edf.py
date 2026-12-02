"""EDF / BDF reader (eegview/edf.py) against files written here, and the oink sample files when present."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eegview import edf as edfmod  # noqa: E402
from eegview.sources import EdfSource  # noqa: E402


def _oink_samples() -> Path:
    """Two public PhysioNet EDF+ files from the oink viewer's repository (its samples/ folder), found through
    $EEGVIEW_OINK_SAMPLES; the tests that need them skip when it is not set."""
    env = os.environ.get("EEGVIEW_OINK_SAMPLES")
    return Path(env) if env else Path("/nonexistent")


OINK = _oink_samples()


def _f(v, w: int) -> bytes:
    s = str(v)
    if len(s) > w:
        s = f"{float(v):.{max(0, w - 6)}g}"[:w]
    return s.encode("latin-1").ljust(w)[:w]


def write_edf(path, signals, record_s: float = 1.0, n_records: int | None = None, annotations=(), bdf=False,
              plus=False, nrec_field=None, truncate: int = 0, start=("01.02.03", "04.05.06"), patient="X X X X",
              recording="Startdate X X X X", ann_spr: int = 60, record_starts=None, discontinuous=False):
    """Write an EDF/BDF(+) file. signals: list of dicts {label, fs, data (physical), dim, pmin, pmax, dmin, dmax}.
    annotations: (onset, duration, text) placed in record 0 after its time-keeping TAL."""
    bps = 3 if bdf else 2
    sigs = [dict(s) for s in signals]
    for s in sigs:
        s.setdefault("dim", "uV")
        s.setdefault("pmin", -3200.0)
        s.setdefault("pmax", 3200.0)
        s.setdefault("dmin", -8388608 if bdf else -32768)
        s.setdefault("dmax", 8388607 if bdf else 32767)
        s["spr"] = int(round(s["fs"] * record_s))
    if n_records is None:
        n_records = int(min(len(s["data"]) / s["spr"] for s in sigs)) if sigs else 1
    has_ann = plus or bool(annotations)
    if has_ann:
        sigs.append({"label": "BDF Annotations" if bdf else "EDF Annotations", "spr": ann_spr, "dim": "",
                     "pmin": -1, "pmax": 1, "dmin": -32768 if not bdf else -8388608,
                     "dmax": 32767 if not bdf else 8388607, "ann": True})
    ns = len(sigs)
    h = bytearray()
    h += (b"\xffBIOSEMI" if bdf else b"0       ")
    h += _f(patient, 80) + _f(recording, 80) + _f(start[0], 8) + _f(start[1], 8)
    h += _f(256 * (ns + 1), 8)
    res = ""
    if plus or has_ann:
        res = ("BDF+" if bdf else "EDF+") + ("D" if discontinuous else "C")
    elif bdf:
        res = "24BIT"
    h += _f(res, 44)
    h += _f(nrec_field if nrec_field is not None else n_records, 8) + _f(record_s, 8) + _f(ns, 4)
    for key, w in (("label", 16), ("transducer", 80), ("dim", 8), ("pmin", 8), ("pmax", 8), ("dmin", 8),
                   ("dmax", 8), ("prefilter", 80), ("spr", 8), ("reserved", 32)):
        for s in sigs:
            h += _f(s.get(key, ""), w)
    assert len(h) == 256 * (ns + 1)
    body = bytearray()
    for r in range(n_records):
        for s in sigs:
            if s.get("ann"):
                t = record_starts[r] if record_starts is not None else r * record_s
                tal = f"+{t:g}\x14\x14\x00".encode()
                if r == 0:
                    for on, du, tx in annotations:
                        d = f"\x15{du:g}" if du else ""
                        tal += f"+{on:g}{d}\x14{tx}\x14\x00".encode("utf-8")
                nb = s["spr"] * bps
                assert len(tal) <= nb, "annotation signal too small"
                body += tal + b"\x00" * (nb - len(tal))
                continue
            x = np.asarray(s["data"][r * s["spr"]:(r + 1) * s["spr"]], np.float64)
            g = (s["dmax"] - s["dmin"]) / (s["pmax"] - s["pmin"])
            d = np.clip(np.round((x - s["pmin"]) * g + s["dmin"]), s["dmin"], s["dmax"]).astype(np.int64)
            if bdf:
                u = (d & 0xFFFFFF).astype(np.uint32)
                b = np.stack([u & 0xFF, (u >> 8) & 0xFF, (u >> 16) & 0xFF], 1).astype(np.uint8)
                body += b.tobytes()
            else:
                body += d.astype("<i2").tobytes()
    data = bytes(h) + bytes(body)
    if truncate:
        data = data[:-truncate]
    Path(path).write_bytes(data)
    return path


def lsb(s) -> float:
    return (s.get("pmax", 3200.0) - s.get("pmin", -3200.0)) / 65535


def test_edf_round_trip_and_header(tmp_path):
    t = np.arange(2560) / 256
    a = 50 * np.sin(2 * np.pi * 3 * t)
    b = np.linspace(-1000, 1000, 2560)
    p = write_edf(tmp_path / "x.edf", [{"label": "EEG Fp1-REF", "fs": 256, "data": a},
                                        {"label": "EEG F7-REF", "fs": 256, "data": b}])
    f = edfmod.EdfFile(p)
    assert f.n_records == 10 and f.header.record_duration == 1.0
    assert [s.label for s in f.data_signals] == ["EEG Fp1-REF", "EEG F7-REF"]
    assert f.header.start == "2003-02-01T04:05:06"
    # EDF+ says "Startdate X" when the date is not known: no start then (plain EDF's recording field is free text).
    q = write_edf(tmp_path / "y.edf", [{"label": "EEG Fp1-REF", "fs": 256, "data": a}], plus=True)
    assert edfmod.EdfFile(q).header.start is None
    q = write_edf(tmp_path / "z.edf", [{"label": "EEG Fp1-REF", "fs": 256, "data": a}], plus=True,
                  recording="Startdate 02-JAN-2003 X X X")
    assert edfmod.EdfFile(q).header.start == "2003-01-02T04:05:06"
    assert f.format_name == "EDF"
    x = f.read_physical([0, 1], [0, 0], [2560, 2560])
    assert np.allclose(x[0], a, atol=0.1) and np.allclose(x[1], b, atol=0.1)
    # a slice in the middle reads only its records and matches
    y = f.read_physical([1], [300], [900])[0]
    assert np.allclose(y, b[300:900], atol=0.1)


def test_mixed_rates_and_units(tmp_path):
    n = 4 * 256
    t256 = np.arange(n) / 256
    t64 = np.arange(n // 4) / 64
    write_edf(tmp_path / "m.edf", [
        {"label": "EEG C3", "fs": 256, "data": 20 * np.sin(2 * np.pi * 2 * t256)},
        {"label": "EEG C4", "fs": 256, "data": 10 * np.cos(2 * np.pi * 2 * t256)},
        {"label": "ECG", "fs": 64, "data": 0.5 * np.sin(2 * np.pi * 1 * t64), "dim": "mV", "pmin": -5, "pmax": 5},
        {"label": "Resp", "fs": 64, "data": np.linspace(0, 1, n // 4), "dim": "a.u.", "pmin": -2, "pmax": 2}])
    src = EdfSource({"id": "t", "root": str(tmp_path)})
    rec = src.open("m.edf")
    assert rec.fs == 256.0
    assert rec.units == ["uV", "uV", "uV", "a.u."]
    assert rec.kinds == ["eeg", "eeg", "ecg", "other"]
    x = rec.read_samples(100, 600)
    assert x.shape == (4, 500)
    # ECG: mV -> uV, interpolated from 64 Hz onto the 256 Hz grid
    true = 500 * np.sin(2 * np.pi * 1 * np.arange(100, 600) / 256)
    assert np.max(np.abs(x[2] - true)) < 3.0
    assert any("mixed sampling rates" in nt for nt in rec.notes)
    # out of range is NaN
    y = rec.read_samples(n - 10, n + 10, [0])
    assert np.isfinite(y[0, :10]).all() and np.isnan(y[0, 10:]).all()
    z = rec.read_samples(-5, 5, [0])
    assert np.isnan(z[0, :5]).all() and np.isfinite(z[0, 5:]).all()


def test_bdf_24bit(tmp_path):
    t = np.arange(2048) / 512
    a = 3000 * np.sin(2 * np.pi * 5 * t) - 1500
    p = write_edf(tmp_path / "x.bdf", [{"label": "Fp1", "fs": 512, "data": a, "pmin": -262144, "pmax": 262143}],
                  bdf=True, annotations=[(0.5, 0, "start")], ann_spr=40)
    f = edfmod.EdfFile(p)
    assert f.header.bdf and f.format_name == "BDF+C"
    x = f.read_physical([0], [0], [2048])[0]
    assert np.allclose(x, a, atol=0.1)
    assert [(a.onset, a.text) for a in f.annotations()] == [(0.5, "start")]


def test_edf_plus_annotations(tmp_path):
    ann = [(1.5, 0, "spike@@EEG F7-REF"), (2.0, 3.5, "seizure"), (7.25, 0, "Ünïcode note")]
    p = write_edf(tmp_path / "a.edf", [{"label": "EEG F7-REF", "fs": 100, "data": np.zeros(1000)}],
                  annotations=ann, plus=True)
    f = edfmod.EdfFile(p)
    assert f.format_name == "EDF+C"
    got = [(a.onset, a.duration, a.text, a.channel) for a in f.annotations()]
    assert got == [(1.5, 0.0, "spike", "EEG F7-REF"), (2.0, 3.5, "seizure", None), (7.25, 0.0, "Ünïcode note", None)]
    assert len(f.data_signals) == 1  # the annotation signal is not a data channel


def test_parse_tals_time_keeping():
    start, items = edfmod.parse_tals(b"+12.5\x14\x14\x00+13\x150.5\x14a\x14b\x14\x00\x00\x00", True)
    assert start == 12.5 and items == [(13.0, 0.5, "a"), (13.0, 0.5, "b")]


def test_edf_plus_d_notes_and_onsets(tmp_path):
    p = write_edf(tmp_path / "d.edf", [{"label": "EEG C3", "fs": 10, "data": np.zeros(30)}], plus=True,
                  discontinuous=True, record_starts=[0, 10, 20], annotations=[(10.5, 0, "after gap")])
    f = edfmod.EdfFile(p)
    assert any("EDF+D" in n for n in f.header.notes)
    # record 1 starts at 10 s in the file's clock but is drawn at 1 s
    assert [a.onset for a in f.annotations()] == [pytest.approx(1.5)]


def test_truncated_and_unknown_record_count(tmp_path):
    sig = [{"label": "EEG C3", "fs": 100, "data": np.arange(1000) % 50}]
    p = write_edf(tmp_path / "t.edf", sig, truncate=250)  # 10 records, the last one cut short
    f = edfmod.EdfFile(p)
    assert f.n_records == 8  # 2000 - 250 bytes of data hold 8 whole records
    assert any("truncated" in n for n in f.header.notes)
    p2 = write_edf(tmp_path / "u.edf", sig, nrec_field=-1)
    f2 = edfmod.EdfFile(p2)
    assert f2.n_records == 10 and any("does not state" in n for n in f2.header.notes)
    x = f.read_physical([0], [700], [1000])[0]
    assert np.isfinite(x[:100]).all() and np.isnan(x[100:]).all()  # samples 800+ are missing


def test_file_object_source(tmp_path):
    p = write_edf(tmp_path / "x.edf", [{"label": "EEG O1", "fs": 128, "data": np.arange(1280) % 100}])
    f = edfmod.EdfFile(io.BytesIO(Path(p).read_bytes()))
    x = f.read_physical([0], [5], [15])[0]
    assert np.allclose(x, np.arange(5, 15), atol=0.1)


def test_not_an_edf(tmp_path):
    p = tmp_path / "bad.edf"
    p.write_bytes(b"hello")
    with pytest.raises(ValueError):
        edfmod.EdfFile(p)


@pytest.mark.skipif(not OINK.is_dir(), reason="oink sample files not present")
@pytest.mark.parametrize("name,ns,fs,dur", [("S001R04.edf", 64, 160.0, 125.0), ("Subject00_1.edf", 21, 500.0, 182.0)])
def test_real_samples(name, ns, fs, dur):
    path = OINK / name
    if not path.is_file():
        pytest.skip(f"{name} not present")
    src = EdfSource({"id": "oink", "root": str(OINK)})
    rec = src.open(name)
    assert len(rec.labels) == ns and rec.fs == fs and rec.duration_s == pytest.approx(dur)
    x = rec.read(10.0, 12.0)
    assert x.shape == (ns, int(2 * fs)) and np.isfinite(x).all()
    if name == "S001R04.edf":
        anns = rec.edf_annotations()
        assert len(anns) == 30 and {a.text for a in anns} == {"T0", "T1", "T2"}
    try:
        import mne
    except ImportError:
        return
    raw = mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
    ref = raw.get_data(start=int(10 * fs), stop=int(12 * fs)) * 1e6
    k = [i for i, kd in enumerate(rec.kinds) if kd in ("eeg", "ecg")]
    assert np.allclose(x[k], ref[k], atol=0.05, rtol=1e-4)


def test_header_reads_are_lazy(tmp_path, monkeypatch):
    """A slice read touches only the records it needs."""
    p = write_edf(tmp_path / "big.edf", [{"label": "EEG C3", "fs": 256, "data": np.zeros(256 * 600)}])
    f = edfmod.EdfFile(p)
    seen = []
    orig = f._pread

    def spy(off, n):
        seen.append(n)
        return orig(off, n)
    monkeypatch.setattr(f, "_pread", spy)
    f.read_physical([0], [256 * 300], [256 * 302])
    assert sum(seen) <= 3 * 512 and os.path.getsize(p) > 100 * sum(seen)
