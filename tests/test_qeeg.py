"""Quantitative EEG measures (eegview/qeeg.py): the documented definitions, service ops and HTTP routes."""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eegview import montage, qeeg, registry  # noqa: E402
from eegview.errors import BadRequest  # noqa: E402
from eegview.montage import TEN_TWENTY  # noqa: E402
from eegview.remote import RemoteBackend, bootstrap  # noqa: E402
from eegview.server import App, make_server  # noqa: E402
from eegview.service import Service  # noqa: E402
from eegview.sources import ArrayRecording  # noqa: E402
from eegview.synthetic import ENTRY  # noqa: E402

FS = 256.0


def make(signals: dict, fs: float = FS):
    """(recording, avg montage) of referential channels 'EEG <name>-REF' holding `signals` [n] in uV."""
    names = list(signals)
    data = np.stack([np.asarray(signals[e], np.float32) for e in names])
    rec = ArrayRecording(None, "test", data, [f"EEG {e}-REF" for e in names], fs, "test")
    return rec, montage.build(rec.labels, rec.kinds, "avg", rec.units)


def noise(names, seconds, sd=5.0, seed=0, fs=FS):
    rng = np.random.default_rng(seed)
    return {e: sd * rng.standard_normal(int(seconds * fs)) for e in names}


def sine(f, seconds, amp=1.0, phase=0.0, fs=FS):
    t = np.arange(int(seconds * fs)) / fs
    return amp * np.sin(2 * np.pi * f * t + phase)


def test_psd_scaling_sine_power_in_uv2():
    w = qeeg.Welch(FS)
    assert w.n == 512 and w.hop == 256 and w.df == 0.5
    for f, band, amp in ((10.0, 2, 20.0), (2.0, 0, 7.0), (20.0, 3, 3.0)):
        x = sine(f, 2.0, amp)[None, None, :]
        p, clean = w.psd(x)
        bp = qeeg.band_power(w, p[:, 0])[0]
        assert clean.all()
        assert bp[band] == pytest.approx(amp ** 2 / 2, rel=1e-6)
        assert bp.sum() == pytest.approx(amp ** 2 / 2, rel=1e-6)


def test_band_edges_lower_included_upper_excluded():
    w = qeeg.Welch(FS)
    for (_, lo, hi), (a, b) in zip(qeeg.BANDS, w.bands):
        assert w.freqs[a] == lo and w.freqs[b - 1] == hi - w.df
    # A 4 Hz sine sits in the first theta bin; the Hann window spreads 1/6 of its power to each neighbour bin.
    p, _ = w.psd(sine(4.0, 2.0, 10.0)[None, None, :])
    bp = qeeg.band_power(w, p[:, 0])[0]
    assert bp[1] / bp[0] == pytest.approx(5.0, rel=1e-6)
    assert qeeg.side("FP1") == "L" and qeeg.side("T4") == "R" and qeeg.side("CZ") == "M" and qeeg.side("FT10") == "R"


def _lateral(seconds=60.0, seed=1):
    """Alpha on the left electrodes, delta on the right, independent phases, small noise everywhere."""
    rng = np.random.default_rng(seed)
    sig = noise(TEN_TWENTY, seconds, sd=1.0, seed=seed)
    for e in qeeg.LEFT:
        sig[e] = sig[e] + sine(10.0, seconds, 20.0, rng.uniform(0, 2 * np.pi))
    for e in qeeg.RIGHT:
        sig[e] = sig[e] + sine(2.0, seconds, 20.0, rng.uniform(0, 2 * np.pi))
    return sig


def test_lateralised_recording_adr_asymmetry_and_pdbsi():
    scipy_signal = pytest.importorskip("scipy.signal")
    sig = _lateral()
    rec, m = make(sig)
    r = qeeg.measures(rec, m, 0.0, 60.0)
    assert r["available"] and r["n_reference"] == 19 and r["segments"] == 59 and not r["sampled"]
    assert [e["name"] for e in r["electrodes"]] == TEN_TWENTY
    # Independent reference: scipy's Welch on the average-referenced signals.
    x = np.stack([sig[e] for e in TEN_TWENTY])
    x = x - x.mean(axis=0)
    f, p = scipy_signal.welch(x, FS, window="hann", nperseg=512, noverlap=256, detrend="constant",
                              scaling="density")
    bands = np.stack([p[:, (f >= lo) & (f < hi)].sum(axis=1) * 0.5 for _, lo, hi in qeeg.BANDS], axis=1)
    for side, names in (("L", qeeg.LEFT), ("R", qeeg.RIGHT)):
        g = bands[[TEN_TWENTY.index(e) for e in names]].mean(axis=0)
        assert r["hemispheres"][side]["adr"] == pytest.approx(g[2] / g[0], rel=1e-3)
        assert r["hemispheres"][side]["power"] == pytest.approx(list(g), rel=1e-3)
    fp1 = bands[0]
    assert r["electrodes"][0]["power"] == pytest.approx(list(fp1), rel=1e-3)
    gl = bands.mean(axis=0)
    assert r["global"]["adr"] == pytest.approx(gl[2] / gl[0], rel=1e-3)
    assert r["global"]["theta_beta"] == pytest.approx(gl[1] / gl[3], rel=1e-3)
    assert r["global"]["slow_fast"] == pytest.approx((gl[0] + gl[1]) / (gl[2] + gl[3]), rel=1e-3)
    assert sum(r["global"]["rel"]) == pytest.approx(1.0, rel=1e-3)
    assert r["hemispheres"]["L"]["adr"] > 10 and r["hemispheres"]["R"]["adr"] < 0.1
    # Lower ADR on the right: the asymmetry index is positive (negative would mean lower on the left).
    assert r["asymmetry"]["hemisphere_ai_adr"] > 0.9
    assert all(p["ai_adr"] > 0.9 for p in r["asymmetry"]["pairs"])
    assert all(t["ai_adr"] > 0.9 for t in r["asymmetry"]["territories"])
    pd = r["asymmetry"]["pdbsi"]
    assert pd["all"] > 0.1 and all(pd[t] > 0.1 for t in ("ACA", "MCA", "PCA"))  # most 1-25 Hz bins are noise
    # pdBSI by hand from scipy's PSDs.
    k = (f >= 1) & (f < 25)
    li = [TEN_TWENTY.index(a) for a, _ in qeeg.PAIRS]
    ri = [TEN_TWENTY.index(b) for _, b in qeeg.PAIRS]
    want = np.abs((p[ri][:, k] - p[li][:, k]) / (p[ri][:, k] + p[li][:, k])).mean()
    assert pd["all"] == pytest.approx(want, rel=1e-3)
    assert r["peak"]["left_hz"] == 10.0  # (the average reference leaks some alpha to the right too)
    assert r["sef95"]["right"] < 5 < r["sef95"]["left"] < 13
    sp = r["spectrum"]
    assert sp["freqs"][0] == 1.0 and sp["freqs"][-1] == 45.0 and len(sp["left"]) == len(sp["freqs"])


def test_symmetric_recording_pdbsi_near_zero():
    rng = np.random.default_rng(3)
    sig = noise(TEN_TWENTY, 60.0, sd=1.0, seed=3)
    for e in TEN_TWENTY:
        sig[e] = sig[e] + sine(10.0, 60.0, 15.0, rng.uniform(0, 2 * np.pi)) + sine(2.0, 60.0, 15.0,
                                                                                    rng.uniform(0, 2 * np.pi))
    r = qeeg.measures(*make(sig), 0.0, 60.0)
    assert r["asymmetry"]["pdbsi"]["all"] < 0.1
    assert abs(r["asymmetry"]["hemisphere_ai_adr"]) < 0.05


def test_artefact_rule_step_and_flat_electrode():
    sig = noise(TEN_TWENTY, 60.0, sd=10.0, seed=4)
    n = int(60 * FS)
    step = np.zeros(n)
    step[int(30 * FS):] = 2000.0
    sig["C3"] = sig["C3"] + step
    # FP2 recorded as the mean of the others: exactly zero on the average reference (a flat electrode).
    others = [e for e in TEN_TWENTY if e != "FP2"]
    sig["FP2"] = np.mean([sig[e] for e in others], axis=0)
    r = qeeg.measures(*make(sig), 0.0, 60.0)
    by = {e["name"]: e for e in r["electrodes"]}
    assert by["FP2"]["clean"] == 0 and by["FP2"]["power"] is None and by["FP2"]["adr"] is None
    assert 0.9 < by["C3"]["clean"] < 1.0  # the two segments over the step are left out
    assert by["C4"]["clean"] == 1.0 and by["O1"]["clean"] == 1.0
    assert by["C3"]["power"][0] < 200  # the step does not leak into delta
    regions = {x["id"]: x for x in r["regions"]}
    assert regions["frontal_R"]["power"] is None and regions["frontal_R"]["adr"] is None
    assert regions["frontal_L"]["adr"] is not None
    assert r["global"]["adr"] is None and r["hemispheres"]["R"]["adr"] is None
    assert r["hemispheres"]["L"]["adr"] is not None
    pairs = {p["l"]: p for p in r["asymmetry"]["pairs"]}
    assert pairs["FP1"]["ai_adr"] is None and pairs["O1"]["ai_adr"] is not None


def test_groups_null_when_an_electrode_is_absent():
    names = [e for e in TEN_TWENTY if e != "O2"] + ["FC1"]
    r = qeeg.measures(*make(noise(names, 20.0, seed=5)), 0.0, 20.0)
    assert [e["name"] for e in r["electrodes"]][-1] == "FC1" and r["n_reference"] == 19
    reg = {x["id"]: x for x in r["regions"]}
    ter = {x["id"]: x for x in r["territories"]}
    assert reg["occipital_R"]["power"] is None and reg["occipital_L"]["power"] is not None
    assert ter["PCA_R"]["adr"] is None and ter["MCA_R"]["adr"] is not None
    assert r["hemispheres"]["R"]["power"] is None
    # the whole-head value uses the 18 electrodes the recording has
    assert r["global"]["power"] is not None and r["global_electrodes"] == 18
    assert {t["id"]: t["ai_adr"] for t in r["asymmetry"]["territories"]}["PCA"] is None
    assert r["asymmetry"]["pairs"][-1] == {"l": "O1", "r": "O2", "ai_adr": None}
    assert r["asymmetry"]["pdbsi"]["all"] is not None  # pairs without a partner are skipped
    assert r["peak"]["posterior_hz"] is None or isinstance(r["peak"]["posterior_hz"], float)
    assert all("FC1" not in x["electrodes"] for x in r["regions"] + r["territories"])


def test_bipolar_only_recording_through_derived_average():
    s = Service()
    info, _ = s.handle("recording", ENTRY, {"rec": "bipolar_5min"})
    assert info["measures"]["available"] and info["measures"]["electrodes"] == 18
    r, _ = s.handle("measures", ENTRY, {"rec": "bipolar_5min", "t0": 10, "t1": 20})
    assert r["available"] and r["segments"] == 9
    names = [e["name"] for e in r["electrodes"]]
    assert "T3" in names and "FT9" in names and "FZ" not in names  # the midline chain is not connected
    assert r["hemispheres"]["L"]["adr"] is not None and r["hemispheres"]["R"]["adr"] is not None
    assert r["global"]["adr"] is not None and r["global_electrodes"] == 16  # the 16 non-midline 10-20 sites
    assert r["peak"]["posterior_hz"] == 10.0


def test_short_span_uses_the_centred_two_seconds():
    s = Service()
    r, _ = s.handle("measures", ENTRY, {"rec": "routine_10min", "t0": 10, "t1": 10.5})
    assert (r["t0"], r["t1"], r["segments"]) == (9.25, 11.25, 1)
    r, _ = s.handle("measures", ENTRY, {"rec": "routine_10min", "t0": 0, "t1": 0.1})
    assert (r["t0"], r["t1"], r["segments"]) == (0.0, 2.0, 1)
    r, _ = s.handle("measures", ENTRY, {"rec": "routine_10min", "t0": 599.5, "t1": 650})
    assert (r["t0"], r["t1"], r["segments"]) == (598.0, 600.0, 1)


def test_long_span_is_sampled_segment_by_segment():
    s = Service()
    rec = s.recording(ENTRY, "routine_10min")
    reads = []
    orig = rec.read_samples

    def spy(s0, s1, idx=None):
        reads.append(s1 - s0)
        return orig(s0, s1, idx)
    rec.read_samples = spy
    try:
        r, _ = s.handle("measures", ENTRY, {"rec": "routine_10min"})
    finally:
        rec.read_samples = orig
    assert r["sampled"] and r["segments"] == 120 and (r["t0"], r["t1"]) == (0.0, 600.0)
    assert len(reads) == 120 and set(reads) == {512}
    r2, _ = s.handle("measures", ENTRY, {"rec": "routine_10min", "t0": 0, "t1": 100})
    assert not r2["sampled"] and r2["segments"] == 99


def test_trend_chunks_concatenate_to_the_whole():
    s = Service()
    whole, _ = s.handle("trends", ENTRY, {"rec": "routine_10min", "epoch": 30})
    assert whole["n_epochs"] == 20 and (whole["e0"], whole["e1"]) == (0, 20) and len(whole["t"]) == 20
    parts = [s.handle("trends", ENTRY, {"rec": "routine_10min", "epoch": 30, "e0": a, "e1": b})[0]
             for a, b in ((13, 20), (0, 7), (7, 13))]
    parts.sort(key=lambda p: p["e0"])

    def series(r):
        out = {"t": r["t"], "clean": r["clean"], "ai_adr": r["ai_adr"], "pdbsi": r["pdbsi"],
               "suppression": r["suppression"], "specL": r["spec"]["L"], "specR": r["spec"]["R"]}
        for k in ("adr", "adr_territory", "rel", "sef95", "power"):
            for kk, v in r[k].items():
                out[k + "." + kk] = v
        return out
    want = series(whole)
    got = {k: sum((series(p)[k] for p in parts), []) for k in want}
    assert got == want
    assert len(want) == 7 + 3 + 6 + 5 + 2 + 2
    assert all(len(v) == 20 for v in want.values())
    assert whole["spec"]["freqs"][0] == 1.0 and whole["spec"]["freqs"][-1] == 30.0
    assert all(v is None or v > 0.9 for v in whole["clean"])
    with pytest.raises(BadRequest, match="at most 240 epochs"):
        s.handle("trends", ENTRY, {"rec": "routine_10min", "epoch": 2})
    with pytest.raises(BadRequest, match="epoch must be between"):
        s.handle("trends", ENTRY, {"rec": "routine_10min", "epoch": 1})
    with pytest.raises(BadRequest):
        s.handle("trends", ENTRY, {"rec": "routine_10min", "e0": 5, "e1": 99})


def test_trend_suppression_on_burst_suppression():
    n = int(120 * FS)
    t = np.arange(n) / FS
    rng = np.random.default_rng(6)
    burst = (t >= 60) & ((t - 60) % 5.0 < 1.5)  # second minute: 1.5 s bursts every 5 s
    amp = np.where(t < 60, 20.0, np.where(burst, 40.0, 1.0))
    sig = {e: amp * rng.standard_normal(n) for e in TEN_TWENTY}
    rec, m = make(sig)
    r = qeeg.trends(rec, m, 60.0, 0, 2)
    assert r["suppression"][0] < 0.02
    assert r["suppression"][1] == pytest.approx(0.7, abs=0.05)
    # A disconnected electrode (flat on the average reference) is left out rather than counted as suppressed.
    sig["FP2"] = np.mean([sig[e] for e in TEN_TWENTY if e != "FP2"], axis=0)
    r2 = qeeg.trends(*make(sig), 60.0, 0, 2)
    assert r2["suppression"][0] < 0.02


def test_peak_frequency_alpha_and_white_noise():
    sig = noise(TEN_TWENTY, 60.0, sd=3.0, seed=7)
    rng = np.random.default_rng(8)
    for e in ("O1", "O2"):
        sig[e] = sig[e] + sine(10.0, 60.0, 30.0, rng.uniform(0, 2 * np.pi))
    r = qeeg.measures(*make(sig), 0.0, 60.0)
    assert r["peak"]["posterior_hz"] == 10.0
    r = qeeg.measures(*make(noise(TEN_TWENTY, 60.0, sd=3.0, seed=9)), 0.0, 60.0)
    assert r["peak"] == {"posterior_hz": None, "left_hz": None, "right_hz": None}


def test_no_average_reference():
    s = Service()
    info, _ = s.handle("recording", ENTRY, {"rec": "overnight_8h"})
    assert info["measures"]["available"] is False and info["measures"]["why"].endswith(".")
    r, _ = s.handle("measures", ENTRY, {"rec": "overnight_8h", "t0": 0, "t1": 30})
    assert r["available"] is False and r["why"][0].isupper() and r["why"].endswith(".")
    r, _ = s.handle("trends", ENTRY, {"rec": "overnight_8h"})
    assert r["available"] is False
    rec, m = make(noise(TEN_TWENTY, 10.0, fs=64.0), fs=64.0)
    r = qeeg.measures(rec, m, 0, 10)
    assert r["available"] is False and "90 Hz" in r["why"]


# ---- HTTP ----

@pytest.fixture(scope="module")
def server():
    reg = registry.parse({"host": [{"id": "here", "ssh": "mycluster"}],
                          "dataset": [{"id": "remote", "host": "here", "format": "synthetic", "root": "/unused"}]},
                         "test.toml")
    app = App(reg, backend_factory=lambda host: RemoteBackend(host, command=[sys.executable, "-u", "-c",
                                                                             bootstrap()], check=None))
    srv = make_server(app, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", app
    srv.shutdown()
    srv.server_close()
    for r in app.remotes.values():
        r.close()


def get(base, path):
    try:
        with urllib.request.urlopen(base + path, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_measures_and_trends(server):
    base, app = server
    st, r = get(base, "/api/measures?ds=synthetic&rec=routine_10min&t0=100&t1=110")
    assert st == 200 and r["available"] and r["segments"] == 9 and len(r["electrodes"]) == 19
    assert [b["id"] for b in r["bands"]] == ["delta", "theta", "alpha", "beta", "gamma"]
    st, t = get(base, "/api/trends?ds=synthetic&rec=routine_10min")
    assert st == 200 and t["epoch_s"] == 60.0 and t["n_epochs"] == 10 and len(t["adr"]["global"]) == 10
    st, e = get(base, "/api/trends?ds=synthetic&rec=routine_10min&epoch=2")
    assert st == 400 and "at most" in e["error"]
    st, r0 = get(base, "/api/measures?ds=synthetic&rec=overnight_8h")
    assert st == 200 and r0["available"] is False and r0["why"]
    # Through the remote worker: the same reply, kept in the local cache.
    st, rr = get(base, "/api/measures?ds=remote&rec=routine_10min&t0=100&t1=110")
    assert st == 200 and rr == r
    n = len(app.remote_cache)
    get(base, "/api/measures?ds=remote&rec=routine_10min&t0=100&t1=110")
    assert len(app.remote_cache) == n and app.remotes["here"].spawns == 1
