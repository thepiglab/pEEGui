"""The public sample recordings shipped in eegview/samples/: they open, carry their annotations, and give measures."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eegview import registry  # noqa: E402
from eegview.service import Service  # noqa: E402

pytestmark = pytest.mark.skipif(not registry.SAMPLES_DIR.is_dir(), reason="no samples folder")


@pytest.fixture(scope="module")
def svc():
    return Service(), dict(registry.SAMPLES_ENTRY)


def test_listing(svc):
    s, e = svc
    items = s.handle("recordings", e, {})[0]["items"]
    assert [(i["id"], round(i["duration_s"])) for i in items] == [
        ("chbmit-chb01_03.edf", 240), ("siena-PN00-1.edf", 150), ("sleepedf-SC4001.edf", 7200)]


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
    rid = "sleepedf-SC4001.edf"
    (tr,) = s.handle("annotations", e, {"rec": rid})[0]["tracks"]
    assert tr["kind"] == "stages" and {i["label"] for i in tr["items"]} == {"W", "N1", "N2", "N3", "R"}
    assert tr["items"][0]["t0"] == 0 and tr["items"][-1]["t1"] == 7200
