"""HTTP API end to end (eegview/server.py) on an ephemeral port: synthetic data, a local EDF dataset, a
"remote" dataset served by a worker subprocess, an offline host, static files and the model endpoints."""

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_edf import write_edf  # noqa: E402

from eegview import registry, tiles  # noqa: E402
from eegview.remote import RemoteBackend, bootstrap  # noqa: E402
from eegview.server import App, make_server  # noqa: E402


class FakeModel:
    calls: list = []

    @staticmethod
    def available():
        return True, ""

    @staticmethod
    def list_models(entries):
        return [{"id": "default", "name": "fake", "weights": True, "window_s": 10.0}]

    @staticmethod
    def read_plan(entry):
        return {"window_s": 10.0, "pad_s": 2.0}

    @staticmethod
    def run(entry, raw, sfreq, names, offset_s, line_freq):
        FakeModel.calls.append((raw.shape, sfreq, list(names), offset_s, line_freq))
        return {"window_s": 10.0, "cuts": "fixed", "rows": [], "skipped": [], "note": "", "x": float("nan")}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    t = np.arange(60 * 128) / 128
    (root / "s1").mkdir()
    write_edf(root / "s1" / "rec1.edf",
              [{"label": f"EEG {e}-REF", "fs": 128, "data": 20 * np.sin(2 * np.pi * (5 + k) * t)}
               for k, e in enumerate(["Fp1", "F7", "T3", "T5", "O1", "Fp2", "F8", "T4", "T6", "O2", "F3", "C3",
                                      "P3", "F4", "C4", "P4", "Fz", "Cz", "Pz"])], annotations=[(5.0, 0, "marker")])
    web = tmp_path_factory.mktemp("web")
    (web / "index.html").write_text("<!doctype html><title>t</title>")
    (web / "js").mkdir()
    (web / "js" / "app.js").write_text("export {}")
    (web / "x.wasm").write_bytes(b"\0asm")
    (tmp_path_factory.getbasetemp() / "secret.txt").write_text("no")
    reg = registry.parse({
        "host": [{"id": "here", "ssh": "mycluster"}, {"id": "gone", "ssh": "offlinehost"}],
        "dataset": [{"id": "local", "root": str(root), "annotations": ["csv"], "line_freq": 50},
                    {"id": "remote", "host": "here", "format": "synthetic", "root": "/unused"},
                    {"id": "away", "host": "gone", "root": "/path/x", "restricted": True}],
        "model": [{"id": "default", "name": "fake", "config": "/path/unused/config.json"}]}, "test.toml")

    def factory(host):
        if host["id"] == "gone":
            return RemoteBackend(host, command=[sys.executable, "-c", "pass"],
                                 check=[sys.executable, "-c", "raise SystemExit(1)"])
        return RemoteBackend(host, command=[sys.executable, "-u", "-c", bootstrap()], check=None)
    app = App(reg, backend_factory=factory, web=web)
    app._model_module = lambda: FakeModel
    srv = make_server(app, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", app
    srv.shutdown()
    srv.server_close()
    for r in app.remotes.values():
        r.close()


def get(base, path, raw=False):
    try:
        with urllib.request.urlopen(base + path, timeout=60) as r:
            body = r.read()
            return r.status, dict(r.headers), body if raw else json.loads(body)
    except urllib.error.HTTPError as e:
        body = e.read()
        return e.code, dict(e.headers), (json.loads(body) if body.startswith(b"{") else body)


def test_datasets(server):
    base, _ = server
    st, h, d = get(base, "/api/datasets")
    assert st == 200 and h["Cache-Control"] == "no-store" and d["registry"] == "test.toml"
    by = {x["id"]: x for x in d["datasets"]}
    assert list(by) == ["local", "remote", "away", "synthetic", "samples"]
    assert by["local"]["where"] == "local" and by["local"]["status"] == "ok" and by["local"]["line_freq"] == 50
    assert by["remote"]["where"] == "here"
    assert by["away"]["status"] == "offline" and "ssh offlinehost" in by["away"]["note"]
    assert by["away"]["restricted"] is True and by["local"]["restricted"] is False


def test_synthetic_flow(server):
    base, _ = server
    st, _, lst = get(base, "/api/recordings?ds=synthetic&limit=2")
    assert st == 200 and lst["total"] == 3 and len(lst["items"]) == 2
    st, _, info = get(base, "/api/recording?ds=synthetic&rec=routine_10min")
    assert st == 200 and info["tile_bins"] == 1024 and info["default_montage"] == "raw"
    assert [m["id"] for m in info["montages"]] == ["raw", "avg", "banana", "transverse", "tcp"]
    assert all("scale" in c for c in info["montages"][2]["channels"])
    st, h, body = get(base, "/api/tile?ds=synthetic&rec=routine_10min&montage=tcp&hp=0.5&lp=70&notch=60&level=3"
                            "&index=1", raw=True)
    assert st == 200 and h["Content-Type"] == "application/octet-stream" and h["Cache-Control"] == "no-store"
    hh, data = tiles.decode(body)
    assert hh["level"] == 3 and hh["index"] == 1 and data.shape == (hh["channels"], 1024, 2)
    assert hh["channels"] == len(info["montages"][4]["channels"])
    st, _, ann = get(base, "/api/annotations?ds=synthetic&rec=routine_10min")
    assert {t["kind"] for t in ann["tracks"]} == {"intervals", "stages", "events", "votes"}


def test_local_edf(server):
    base, _ = server
    st, _, lst = get(base, "/api/recordings?ds=local&q=REC")
    assert lst["items"][0]["id"] == "s1/rec1.edf" and lst["items"][0]["duration_s"] == 60
    st, _, info = get(base, "/api/recording?ds=local&rec=s1%2Frec1.edf")
    assert info["fs"] == 128 and info["info"]["format"] == "EDF+C" and info["line_freq"] == 50
    st, _, ann = get(base, "/api/annotations?ds=local&rec=s1/rec1.edf")
    assert ann["tracks"][0]["items"] == [{"t0": 5.0, "t1": 5.0, "label": "marker"}]


def test_errors(server):
    base, _ = server
    assert get(base, "/api/recordings?ds=nope")[0] == 404
    st, h, e = get(base, "/api/recording?ds=synthetic&rec=nope")
    assert st == 404 and "nope" in e["error"] and h["Cache-Control"] == "no-store"
    assert get(base, "/api/tile?ds=synthetic&rec=routine_10min&level=40")[0] == 400
    assert get(base, "/api/tile?ds=synthetic&rec=routine_10min&level=x")[0] == 400
    assert get(base, "/api/recording?ds=local&rec=../../etc/passwd")[0] == 400
    assert get(base, "/api/recordings")[0] == 400
    assert get(base, "/api/nothing")[0] == 404
    st, _, e = get(base, "/api/recordings?ds=away")
    assert st == 503 and e["error"] == "ssh connection to offlinehost is not open: run `ssh offlinehost` in a terminal"


def test_remote_dataset_through_worker(server):
    base, app = server
    st, _, info = get(base, "/api/recording?ds=remote&rec=bipolar_5min")
    assert st == 200 and info["fs"] == 256
    st, _, body = get(base, "/api/tile?ds=remote&rec=bipolar_5min&montage=banana&level=0&index=0", raw=True)
    assert st == 200 and tiles.decode(body)[0]["valid_bins"] == 1024
    assert app.remotes["here"].spawns == 1 and app.remotes["gone"].spawns == 0


def test_static(server):
    base, _ = server
    st, h, body = get(base, "/", raw=True)
    assert st == 200 and h["Content-Type"].startswith("text/html") and h["Cache-Control"] == "no-cache"
    st, h, _ = get(base, "/js/app.js", raw=True)
    assert st == 200 and h["Content-Type"].startswith("text/javascript")
    assert get(base, "/x.wasm", raw=True)[1]["Content-Type"] == "application/wasm"
    assert get(base, "/../secret.txt", raw=True)[0] == 404
    assert get(base, "/%2e%2e/secret.txt", raw=True)[0] == 404
    assert get(base, "/missing.css", raw=True)[0] == 404


def test_models(server):
    base, _ = server
    st, _, m = get(base, "/api/models")
    assert st == 200 and m["models"][0]["id"] == "default"
    FakeModel.calls.clear()
    st, _, r = get(base, "/api/model/run?ds=synthetic&rec=routine_10min&model=default&t0=1.0")
    assert st == 200 and r["model"] == "default" and r["t0"] == 1.0 and r["x"] is None
    shape, fs, names, offset, line = FakeModel.calls[0]
    assert fs == 256.0 and shape == (21, int(13 * 256)) and offset == pytest.approx(1.0) and line == 60.0
    assert names[0] == "EEG Fp1-REF" and "ECG" not in names
    get(base, "/api/model/run?ds=synthetic&rec=routine_10min&model=default&t0=1.0")
    assert len(FakeModel.calls) == 1  # cached
    st, _, r = get(base, "/api/model/run?ds=synthetic&rec=routine_10min&model=default&t0=100")
    assert FakeModel.calls[-1][0][1] == int(14 * 256) and FakeModel.calls[-1][3] == pytest.approx(2.0)
    assert get(base, "/api/model/run?ds=synthetic&rec=routine_10min&model=nope&t0=1")[0] == 404
    assert get(base, "/api/model/run?ds=synthetic&rec=routine_10min&t0=9999")[0] == 400


def test_models_without_module(server):
    base, app = server
    saved = app._model_module

    def broken():
        raise ImportError("no torch here")
    app._model_module = broken
    try:
        st, _, m = get(base, "/api/models")
        assert st == 200 and m["models"] == [] and m["available"] is False and "no torch" in m["why"]
        st, _, e = get(base, "/api/model/run?ds=synthetic&rec=routine_10min&t0=5")
        assert st == 400 and e["error"] == m["why"]
    finally:
        app._model_module = saved


def test_models_unavailable_without_eegfm(server, monkeypatch, capfd):
    """The real overlay module when neither eegfm nor torch can be imported: an empty list saying why, a clean 400
    for a run, and no traceback on the server's stderr."""
    from eegview import model as vm

    base, app = server
    saved = app._model_module
    monkeypatch.delenv("EEGVIEW_EEGFM_SRC", raising=False)
    monkeypatch.setattr(vm, "_findable", lambda name: name not in ("eegfm", "torch"))
    app._model_module = lambda: vm
    try:
        st, _, m = get(base, "/api/models")
        assert st == 200 and m == {"models": [], "available": False, "why": m["why"]}
        assert "eegfm" in m["why"] and "torch" in m["why"] and m["why"].endswith(".")
        st, _, e = get(base, "/api/model/run?ds=synthetic&rec=routine_10min&model=default&t0=5")
        assert st == 400 and e == {"error": m["why"]}
    finally:
        app._model_module = saved
    assert "Traceback" not in capfd.readouterr().err


def test_models_none_registered(server):
    base, app = server
    saved = app.registry.models
    app.registry.models = []
    try:
        st, _, m = get(base, "/api/models")
        assert st == 200 and m == {"models": [], "available": True}
    finally:
        app.registry.models = saved
