"""Recording sources and listing (eegview/sources.py, synthetic.py)."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_edf import write_edf  # noqa: E402

from eegview import sources  # noqa: E402
from eegview.errors import BadRequest, NotFound  # noqa: E402
from eegview.service import Service  # noqa: E402
from eegview.synthetic import ENTRY, SyntheticSource  # noqa: E402


def small_edf(path, seconds=10, fs=100, value=0.0, labels=("EEG Fp1-REF", "EEG F7-REF")):
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_edf(path, [{"label": lab, "fs": fs, "data": np.full(seconds * fs, value + i)}
                            for i, lab in enumerate(labels)])


def test_glob_and_natural_sort():
    m = sources.Matcher(None, ["*Hypnogram*", "*_sleepscoring.edf"])
    assert m("a.edf") and m("x/y/a.EDF") and m("z.bdf")
    assert not m("SC4001EC-Hypnogram.edf") and not m("SN1_sleepscoring.edf") and not m("a.txt")
    assert sources.Matcher("chb??/*.edf", None)("chb01/chb01_03.edf")
    assert not sources.Matcher("chb??/*.edf", None)("chb01/x/chb01_03.edf")
    ids = ["chb10/a.edf", "chb2/a.edf", "chb1/b10.edf", "chb1/b9.edf"]
    assert sorted(ids, key=sources.natural_key) == ["chb1/b9.edf", "chb1/b10.edf", "chb2/a.edf", "chb10/a.edf"]
    for bad in ("../x.edf", "/etc/passwd", "a/../../b.edf", ""):
        with pytest.raises(BadRequest):
            sources.safe_rel(bad)


def test_edf_listing(tmp_path):
    for p in ("s1/r2.edf", "s1/r10.edf", "s2/r1.EDF", "s2/r1-Hypnogram.edf", "notes.txt"):
        if p.endswith("txt"):
            (tmp_path / p).write_text("x")
        else:
            small_edf(tmp_path / p, seconds=7)
    entry = {"id": "d", "format": "edf", "root": str(tmp_path), "exclude": ["*Hypnogram*"]}
    s = Service()
    r, _ = s.handle("recordings", entry, {})
    assert [i["id"] for i in r["items"]] == ["s1/r2.edf", "s1/r10.edf", "s2/r1.EDF"]
    assert r["items"][0]["group"] == "s1" and r["items"][0]["name"] == "r2" and r["items"][0]["duration_s"] == 7
    r, _ = s.handle("recordings", entry, {"q": "R1", "offset": 1, "limit": 1})
    assert r["total"] == 2 and [i["id"] for i in r["items"]] == ["s2/r1.EDF"]
    with pytest.raises(NotFound):
        s.handle("recording", entry, {"rec": "s2/r1-Hypnogram.edf"})
    with pytest.raises(BadRequest):
        s.handle("recording", entry, {"rec": "../x.edf"})
    with pytest.raises(NotFound):
        s.handle("recordings", {**entry, "root": str(tmp_path / "missing")}, {})


def test_store_source(tmp_path):
    arr = tmp_path / "arrays" / "sub1"
    arr.mkdir(parents=True)
    names = ["FP1-F7", "F7-T3", "T3-T5"]
    lines = []
    for k, n in enumerate(["sub1/rec2.npy", "sub1/rec10.npy", "sub1/rec1.npy"]):
        x = (np.arange(3 * 2000).reshape(3, 2000) % 97 / 10.0 + k).astype(np.float16)
        np.save(tmp_path / "arrays" / n, np.asfortranarray(x))
        lines.append({"file": n, "n_samples": 2000, "sfreq": 200.0, "ch_names": names, "subject": "sub1",
                      "session": "", "duration_s": 10.0, "offset_s": 2.0 if k == 0 else 0.0,
                      "annotations": [{"onset": 3.0, "duration": 1.0, "description": "seizure"}] if k == 0 else []})
    (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps(d) for d in lines) + "\n\n")
    (tmp_path / "preprocess_config.json").write_text(json.dumps({"montage": "tcp20", "sfreq": 200.0,
                                                                 "unit_uv": 100.0}))
    entry = {"id": "st", "format": "store", "root": str(tmp_path), "annotations": ["manifest"]}
    s = Service()
    r, _ = s.handle("recordings", entry, {})
    assert [i["id"] for i in r["items"]] == ["sub1/rec1.npy", "sub1/rec2.npy", "sub1/rec10.npy"]
    assert r["items"][1]["has_annotations"] is True and r["items"][0]["has_annotations"] is False
    assert r["items"][0]["duration_s"] == 10.0 and r["items"][0]["group"] == "sub1"
    info, _ = s.handle("recording", entry, {"rec": "sub1/rec2.npy"})
    assert info["fs"] == 200.0 and info["duration_s"] == 10.0
    assert [m["id"] for m in info["montages"] if m["available"]][:1] == ["raw"]
    raw, payload = s.handle("raw", entry, {"rec": "sub1/rec2.npy", "t0": 1.0, "t1": 2.0, "kinds": ["eeg"]})
    x = np.frombuffer(payload, "<f4").reshape(raw["channels"], raw["n"])
    ref = np.load(tmp_path / "arrays" / "sub1" / "rec2.npy")[:, 200:400].astype(np.float32) * 100
    assert raw["names"] == names and np.allclose(x, ref)
    a, _ = s.handle("annotations", entry, {"rec": "sub1/rec2.npy"})
    assert a["tracks"][0]["items"] == [{"t0": 1.0, "t1": 2.0, "label": "seizure"}]  # shifted by offset_s
    rec = s.recording(entry, "sub1/rec2.npy")
    assert isinstance(rec.arr, np.memmap)


def test_manifest_triples(tmp_path):
    from eegview.annotations import ADAPTERS

    class R:
        meta = {"annotations": [[5.0, 0.0, "T1"], [1.0, 2.0, "T0"], ["bad"]]}
        duration_s = 100.0
    (t,) = ADAPTERS["manifest"]({}, R())
    assert [(i["t0"], i["t1"], i["label"]) for i in t["items"]] == [(1, 3, "T0"), (5, 5, "T1")]


def test_zip_source(tmp_path):
    a = small_edf(tmp_path / "src" / "a.edf", value=5.0)
    b = small_edf(tmp_path / "src" / "b.edf", value=-3.0)
    z = tmp_path / "set.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.write(a, "data/s1/a.edf")
        f.write(b, "data/s1/b.edf")
        f.writestr("data/s1/a.annotations.csv", "onset,duration,label\n1,2,artifact\n")
        f.writestr("README.txt", "hi")
    entry = {"id": "z", "format": "zip-edf", "root": str(z), "annotations": ["csv"]}
    s = Service()
    r, _ = s.handle("recordings", entry, {})
    assert [i["id"] for i in r["items"]] == ["data/s1/a.edf", "data/s1/b.edf"]
    res, payload = s.handle("raw", entry, {"rec": "data/s1/b.edf", "t0": 0, "t1": 1})
    x = np.frombuffer(payload, "<f4").reshape(res["channels"], res["n"])
    assert np.allclose(x[0], -3.0, atol=0.1) and np.allclose(x[1], -2.0, atol=0.1)
    ann, _ = s.handle("annotations", entry, {"rec": "data/s1/a.edf"})
    assert ann["tracks"][0]["items"] == [{"t0": 1.0, "t1": 3.0, "label": "artifact"}]
    info, _ = s.handle("recording", entry, {"rec": "data/s1/a.edf"})
    assert any("zip" in n for n in info["info"]["notes"])
    assert sources.ZIP_MEMBER_CACHE.get((str(z), "data/s1/a.edf")) is not None
    with pytest.raises(NotFound):
        s.handle("recording", entry, {"rec": "README.txt"})


def test_synthetic_deterministic_per_span():
    src = SyntheticSource(ENTRY)
    for rid in ("routine_10min", "overnight_8h", "bipolar_5min"):
        rec = src.open(rid)
        whole = rec.read_samples(9000, 14000)
        part = SyntheticSource(ENTRY).open(rid).read_samples(10234, 11500, [0, 2])
        assert np.array_equal(whole[[0, 2], 1234:2500], part)
        assert np.isfinite(whole).all()
    rec = src.open("overnight_8h")
    assert rec.duration_s == 8 * 3600 and rec.fs == 100.0
    tail = rec.read_samples(rec.n_samples - 5, rec.n_samples + 5)
    assert np.isfinite(tail[:, :5]).all() and np.isnan(tail[:, 5:]).all()
    with pytest.raises(NotFound):
        src.open("nope")


def test_raw_op(tmp_path):
    small_edf(tmp_path / "r.edf", labels=("EEG Fp1-REF", "EEG F7-REF", "ECG"))
    entry = {"id": "d", "format": "edf", "root": str(tmp_path)}
    s = Service()
    res, payload = s.handle("raw", entry, {"rec": "r.edf", "t0": 9.5, "t1": 20.0})
    assert res["names"] == ["EEG Fp1-REF", "EEG F7-REF"] and res["n"] == 50 and res["t0"] == 9.5
    res, payload = s.handle("raw", entry, {"rec": "r.edf", "t0": 0, "t1": 1, "channels": ["ECG"]})
    assert res["names"] == ["ECG"] and len(payload) == 4 * 100
    with pytest.raises(BadRequest):
        s.handle("raw", entry, {"rec": "r.edf", "channels": ["nope"]})
