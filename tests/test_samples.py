"""The public sample recordings shipped in eegview/samples/: they open, carry their annotations, and give measures."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eegview import registry  # noqa: E402
from eegview.montage import normalize_name  # noqa: E402
from eegview.service import Service  # noqa: E402

pytestmark = pytest.mark.skipif(not registry.SAMPLES_DIR.is_dir(), reason="no samples folder")


@pytest.fixture(scope="module")
def svc():
    return Service(), dict(registry.SAMPLES_ENTRY)


def test_listing(svc):
    s, e = svc
    items = s.handle("recordings", e, {})[0]["items"]
    assert [(i["id"], round(i["duration_s"])) for i in items] == [
        ("adftd-sub-001.edf", 180), ("adftd-sub-060.edf", 180), ("chbmit-chb01_03.edf", 240),
        ("eegmmidb-S001R04.edf", 125), ("hmc-SN001.edf", 3600), ("nmt-0000137.edf", 240), ("siena-PN00-1.edf", 150)]


SEIZURES = [("chbmit-chb01_03.edf", 96, 136), ("siena-PN00-1.edf", 40, 110)]


@pytest.mark.parametrize("rid, t0, t1", SEIZURES)
def test_seizure_recordings(svc, rid, t0, t1):
    s, e = svc
    info = s.handle("recording", e, {"rec": rid})[0]
    assert info["start"] is None and info["measures"]["available"]
    (tr,) = s.handle("annotations", e, {"rec": rid})[0]["tracks"]
    assert [(i["t0"], i["t1"], i["label"]) for i in tr["items"]] == [(t0, t1, "seizure")]
    m = s.handle("measures", e, {"rec": rid, "t0": t0, "t1": t0 + 10})[0]
    assert m["available"] and m["global"]["adr"] is not None


def test_sleep_recording(svc):
    s, e = svc
    rid = "hmc-SN001.edf"
    (tr,) = s.handle("annotations", e, {"rec": rid})[0]["tracks"]
    assert tr["kind"] == "stages" and {i["label"] for i in tr["items"]} == {"W", "N1", "N2", "N3", "R"}
    assert tr["items"][0]["t0"] == 0 and tr["items"][-1]["t1"] == 3600
    assert all(a["t1"] == b["t0"] for a, b in zip(tr["items"], tr["items"][1:]))


def test_sleep_recording_channels(svc):
    """The recording reply lists the four EEG channels as recorded; with the `EEG ` prefix and the mastoid
    reference stripped they are the sleep head's F4, C4, O2 and C3."""
    s, e = svc
    info = s.handle("recording", e, {"rec": "hmc-SN001.edf"})[0]
    (raw,) = [m for m in info["montages"] if m["id"] == "raw"]
    names = [c["name"] for c in raw["channels"]]
    assert names == ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2"]
    assert [normalize_name(n) for n in names] == ["F4", "C4", "O2", "C3"]


@pytest.mark.parametrize("rid, n, label", [("eegmmidb-S001R04.edf", 30, "left fist imagery"),
                                           ("adftd-sub-001.edf", 1, "Alzheimer's disease"),
                                           ("adftd-sub-060.edf", 1, "Healthy control"),
                                           ("nmt-0000137.edf", 51, None)])
def test_more_samples_annotations(svc, rid, n, label):
    s, e = svc
    (tr,) = s.handle("annotations", e, {"rec": rid})[0]["tracks"]
    assert len(tr["items"]) == n
    if label:
        assert label in {i["label"] for i in tr["items"]}


@pytest.mark.parametrize("rid, hz", [("chbmit-chb01_03.edf", 60.0), ("hmc-SN001.edf", 50.0),
                                     ("siena-PN00-1.edf", 50.0)])
def test_samples_line_freq(svc, rid, hz):
    s, e = svc
    assert s.handle("recording", e, {"rec": rid})[0]["line_freq"] == hz
