"""Recording listings: the guided directory walk, the worker's `listing` / `page_info` ops, the local disk cache for
remote datasets and the "building" state (eegview/listing.py)."""

from __future__ import annotations

import gzip
import json
import os
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_edf import write_edf  # noqa: E402

from eegview import listing, registry, sources  # noqa: E402
from eegview.errors import Offline  # noqa: E402
from eegview.remote import RemoteBackend, bootstrap  # noqa: E402
from eegview.server import App  # noqa: E402
from eegview.service import Service  # noqa: E402


def make_tree(root: Path, n_subj=30, n_sess=4, n_rec=25) -> list:
    """subjects/sessions/recordings as empty-ish files (listing never opens them), plus decoys."""
    names = []
    for i in range(n_subj):
        for j in range(n_sess):
            d = root / f"s{i}" / f"sess{j}"
            d.mkdir(parents=True, exist_ok=True)
            for k in range(n_rec):
                (d / f"t{k}.edf").write_bytes(b"")
                names.append(f"s{i}/sess{j}/t{k}.edf")
            (d / "notes.txt").write_bytes(b"")
    (root / "s0" / "sess0" / "deeper").mkdir()
    (root / "s0" / "sess0" / "deeper" / "x.edf").write_bytes(b"")  # depth 4: not matched by */*/*.edf
    (root / "s1" / "dir.edf").mkdir()  # a directory named like a recording
    (root / ".hidden" / "a").mkdir(parents=True)
    (root / ".hidden" / "a" / "h.edf").write_bytes(b"")
    (root / "top.EDF").write_bytes(b"")
    (root / "s2" / "sess1" / "t3-Hypnogram.edf").write_bytes(b"")
    return names


def brute(root: Path, m: sources.Matcher) -> list:
    out = []
    for d, dirs, fs in os.walk(root):
        dirs[:] = [x for x in dirs if not x.startswith(".")]
        rd = os.path.relpath(d, root).replace(os.sep, "/")
        out += [r for r in ((f if rd == "." else rd + "/" + f) for f in fs) if m(r)]
    return sorted(out)


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("tree")
    make_tree(root)
    return root


@pytest.mark.parametrize("glob,exclude", [("*/*/*.edf", ["*Hypnogram*"]), (None, None), ("s1?/*/t1*.edf", None),
                                          (["*.edf", "*/*/*.edf"], None), ("**/sess2/*.edf", None)])
def test_walk_matches_full_walk(tree, glob, exclude, monkeypatch):
    m = sources.Matcher(glob, exclude)
    want = brute(tree, m)

    def no_stat(*a, **k):
        raise AssertionError("stat called")
    monkeypatch.setattr(os, "stat", no_stat)
    monkeypatch.setattr(os, "lstat", no_stat)
    got = sources.walk(str(tree), m)
    monkeypatch.undo()
    assert sorted(got) == want and len(want) > 0


def test_worker_listing_matches_worker_paging(tree):
    entry = {"id": "t", "format": "edf", "root": str(tree), "glob": "*/*/*.edf", "exclude": ["*Hypnogram*"]}
    s = Service()
    res, payload = s.handle("listing", entry, {})
    doc = json.loads(zlib.decompress(payload))
    items = sources.unpack_items(doc["items"])
    assert res["total"] == len(items) == 30 * 4 * 25
    ids = [it["id"] for it in items]
    assert ids.index("s0/sess0/t2.edf") < ids.index("s0/sess0/t10.edf")  # natural order
    assert ids.index("s2/sess0/t0.edf") < ids.index("s10/sess0/t0.edf")
    for q, off, lim in ((None, 0, 200), ("T1", 7, 50), ("s1/", 0, 5000), ("sess3/t24", 3, 3), ("zzz", 0, 10),
                        (None, 2990, 200)):
        w, _ = s.handle("recordings", entry, {"q": q, "offset": off, "limit": lim})
        loc = sources.page(items, q, off, lim)
        assert loc["total"] == w["total"] and loc["offset"] == w["offset"]
        assert [(i["id"], i["group"], i["name"]) for i in loc["items"]] == \
            [(i["id"], i["group"], i["name"]) for i in w["items"]]


def test_page_info_opens_by_id(tmp_path, monkeypatch):
    for k in range(3):
        (tmp_path / "a").mkdir(exist_ok=True)
        write_edf(tmp_path / "a" / f"r{k}.edf", [{"label": "EEG C3", "fs": 10, "data": np.zeros(10 * (k + 2))}])
    entry = {"id": "t", "format": "edf", "root": str(tmp_path)}
    monkeypatch.setattr(sources, "walk", lambda *a: (_ for _ in ()).throw(AssertionError("walked")))
    res, _ = Service().handle("page_info", entry, {"ids": ["a/r0.edf", "a/r2.edf", "../x.edf", "a/nope.txt"]})
    assert res["items"] == {"a/r0.edf": {"duration_s": 2.0, "has_annotations": None},
                            "a/r2.edf": {"duration_s": 4.0, "has_annotations": None}}


def test_cache_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("EEGVIEW_CACHE", str(tmp_path / "c"))
    entry = {"id": "x", "host": "h", "root": "/r", "format": "edf", "glob": ["*/*.edf"]}
    items = [sources.item("a/t2.edf"), sources.item("a/t10.edf", 3.0, True), sources.item("b/z.npy", group="subj")]
    p = listing.write_cache(entry, items, 1234.5)
    assert p.parent == tmp_path / "c" and p.name.startswith("listing-x-") and p.name.endswith(".json.gz")
    got, made = listing.read_cache(entry)
    assert got == items and made == 1234.5
    assert listing.read_cache({**entry, "glob": ["*.edf"]}) is None  # another entry, another key
    assert listing.read_cache({**entry, "name": "renamed"}) == (items, 1234.5)  # name is not part of the key
    p.write_bytes(b"garbage")
    assert listing.read_cache(entry) is None
    assert [f.name for f in (tmp_path / "c").iterdir()] == [p.name]


class FakeRemote:
    """A remote backend served by a local Service, with a gate on the listing op and an offline switch."""

    def __init__(self):
        self.service = Service()
        self.gate = threading.Event()
        self.gate.set()
        self.offline = False
        self.calls = []

    def status(self):
        return ("offline", "ssh connection to fake is not open: run `ssh fake` in a terminal") if self.offline \
            else ("ok", "")

    def handle(self, op, entry, args=None, timeout=None):
        self.calls.append((op, dict(args or {}), timeout))
        if self.offline:
            raise Offline("ssh connection to fake is not open: run `ssh fake` in a terminal")
        if op == "listing":
            assert self.gate.wait(10)
        return self.service.handle(op, entry, args or {})


@pytest.fixture
def remote_app(tmp_path, monkeypatch):
    data = tmp_path / "data"
    names = make_tree(data, n_subj=12, n_sess=2, n_rec=12)
    for k in (0, 1):
        write_edf(data / "s0" / "sess0" / f"t{k}.edf", [{"label": "EEG C3", "fs": 10, "data": np.zeros(10 * 7)}])
    cache = tmp_path / "cache"
    home = tmp_path / "home"
    work = tmp_path / "cwd"
    home.mkdir()
    work.mkdir()
    monkeypatch.setenv("EEGVIEW_CACHE", str(cache))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(work)
    reg = registry.parse({"host": [{"id": "h", "ssh": "fake"}],
                          "dataset": [{"id": "big", "host": "h", "root": str(data), "glob": "*/*/*.edf",
                                       "exclude": ["*Hypnogram*"], "listing_ttl_days": 2}]}, None)
    fake = FakeRemote()
    app = App(reg, backend_factory=lambda host: fake)
    return app, fake, reg, data, cache, names, (home, work)


def rec(app, query: str) -> dict:
    q = dict(p.split("=", 1) for p in query.split("&") if p)
    return json.loads(app.api("recordings", {"ds": "big", **q})[2])


def wait_ready(app, query="", limit_s=10.0) -> dict:
    t = time.time()
    while time.time() - t < limit_s:
        r = rec(app, query)
        if r["listing"]["state"] == "ready":
            return r
        time.sleep(0.02)
    raise AssertionError("listing never became ready")


def snapshot(*dirs) -> set:
    return {str(p) for d in dirs for p in Path(d).rglob("*")}


def test_building_then_ready_then_cache(remote_app):
    app, fake, reg, data, cache, names, (home, work) = remote_app
    before = snapshot(data, home, work)
    fake.gate.clear()
    r = rec(app, "q=sess1")
    assert r == {"total": None, "offset": 0, "items": [], "listing": {"state": "building", "elapsed_s": r[
        "listing"]["elapsed_s"]}}
    time.sleep(0.15)
    r2 = rec(app, "")
    assert r2["listing"]["state"] == "building" and r2["listing"]["elapsed_s"] >= 0.1
    assert [c[0] for c in fake.calls] == ["listing"]  # one build, however many requests
    assert fake.calls[0][2] == listing.DEFAULT_LISTING_TIMEOUT_S
    fake.gate.set()
    r = wait_ready(app, "limit=5")
    assert r["total"] == len(names) and [i["id"] for i in r["items"]][:3] == [
        "s0/sess0/t0.edf", "s0/sess0/t1.edf", "s0/sess0/t2.edf"]
    assert r["items"][0]["duration_s"] == 7.0 and r["items"][2]["duration_s"] is None  # t2 is an empty file
    assert fake.calls[-1][0] == "page_info" and len(fake.calls[-1][1]["ids"]) == 5
    files = list(cache.iterdir())
    assert len(files) == 1 and files[0].name.endswith(".json.gz")
    with gzip.open(files[0]) as f:
        assert len(json.loads(f.read())["items"]) == len(names)
    # a new server process answers from the disk cache without asking for a listing
    app2 = App(reg, backend_factory=lambda host: fake)
    fake.calls.clear()
    r = rec(app2, "q=T1&offset=2&limit=3")
    assert r["listing"]["state"] == "ready" and [c[0] for c in fake.calls] == ["page_info"]
    worker, _ = fake.service.handle("recordings", app.worker_entry(reg.dataset("big")),
                                    {"q": "T1", "offset": 2, "limit": 3})
    assert r["total"] == worker["total"] and [i["id"] for i in r["items"]] == [i["id"] for i in worker["items"]]
    assert snapshot(data, home, work) == before  # nothing written outside the cache directory


def test_offline_with_cache_returns_page_without_durations(remote_app):
    app, fake, reg, data, cache, names, _ = remote_app
    wait_ready(app)
    app2 = App(reg, backend_factory=lambda host: fake)
    fake.offline = True
    r = rec(app2, "limit=3")
    assert r["total"] == len(names) and [i["duration_s"] for i in r["items"]] == [None, None, None]
    assert "not open" in r["listing"]["note"]


def test_offline_without_cache_is_503(remote_app):
    app, fake, *_ = remote_app
    fake.offline = True
    with pytest.raises(Offline):
        app.api("recordings", {"ds": "big"})
    assert [c[0] for c in fake.calls] == []


def test_ttl_expiry_and_refresh(remote_app):
    app, fake, reg, data, cache, names, _ = remote_app
    wait_ready(app)
    entry = reg.dataset("big")
    items, made = listing.read_cache(entry)
    listing.write_cache(entry, items, time.time() - 3 * 86400)  # older than listing_ttl_days = 2
    app2 = App(reg, backend_factory=lambda host: fake)
    fake.calls.clear()
    fake.gate.clear()
    assert rec(app2, "")["listing"]["state"] == "building"
    fake.gate.set()
    assert wait_ready(app2)["total"] == len(names)
    assert listing.read_cache(entry)[1] > time.time() - 60  # rewritten
    (data / "s0" / "sess0" / "t99.edf").write_bytes(b"")
    assert rec(app2, "")["total"] == len(names)  # cached: the new file is not seen yet
    fake.calls.clear()
    fake.gate.clear()
    assert rec(app2, "refresh=1")["listing"]["state"] == "building"
    assert fake.calls[0][:2] == ("listing", {"refresh": 1})
    fake.gate.set()
    assert wait_ready(app2)["total"] == len(names) + 1


def test_listing_error_is_reported_once(remote_app):
    app, fake, reg, data, *_ = remote_app
    reg.dataset("big")["root"] = str(data / "missing")
    assert rec(app, "")["listing"]["state"] == "building"
    t = time.time()
    while time.time() - t < 10:
        try:
            r = rec(app, "")
        except Exception as e:
            assert getattr(e, "status", None) == 404
            break
        assert r["listing"]["state"] == "building"
        time.sleep(0.02)
    else:
        raise AssertionError("no error")
    assert rec(app, "")["listing"]["state"] == "building"  # the next request starts again


def test_local_slow_walk_builds_in_background(tmp_path, monkeypatch):
    make_tree(tmp_path, n_subj=3, n_sess=2, n_rec=3)
    reg = registry.parse({"dataset": [{"id": "loc", "root": str(tmp_path), "glob": "*/*/*.edf",
                                       "exclude": ["*Hypnogram*"]}]}, None)
    app = App(reg)
    real = sources.walk
    gate = threading.Event()

    def slow(*a):
        gate.wait(10)
        return real(*a)
    monkeypatch.setattr(sources, "walk", slow)
    monkeypatch.setattr(listing, "LOCAL_WAIT_S", 0.1)
    r = json.loads(app.api("recordings", {"ds": "loc"})[2])
    assert r["total"] is None and r["listing"]["state"] == "building"
    gate.set()
    t = time.time()
    while r["listing"]["state"] != "ready" and time.time() - t < 10:
        time.sleep(0.02)
        r = json.loads(app.api("recordings", {"ds": "loc"})[2])
    assert r["total"] == 18
    monkeypatch.setattr(listing, "LOCAL_WAIT_S", 2.0)
    r = json.loads(app.api("recordings", {"ds": "loc", "refresh": "1"})[2])
    assert r["listing"]["state"] == "ready" and r["total"] == 18  # a fast walk answers within 2 s


def test_listing_through_worker_subprocess(tmp_path, monkeypatch):
    names = make_tree(tmp_path / "d", n_subj=5, n_sess=2, n_rec=11)
    monkeypatch.setenv("EEGVIEW_CACHE", str(tmp_path / "cache"))
    reg = registry.parse({"host": [{"id": "h", "ssh": "local"}],
                          "dataset": [{"id": "big", "host": "h", "root": str(tmp_path / "d"),
                                       "glob": "*/*/*.edf", "exclude": ["*Hypnogram*"], "listing_timeout_s": 30}]},
                         None)
    app = App(reg, backend_factory=lambda h: RemoteBackend(h, command=[sys.executable, "-u", "-c", bootstrap()],
                                                           check=None))
    try:
        assert rec(app, "")["listing"]["state"] == "building"
        r = wait_ready(app, "q=t10&limit=4", 30)
        assert r["total"] == len([n for n in names if "t10" in n]) and r["items"][0]["id"] == "s0/sess0/t10.edf"
    finally:
        for b in app.remotes.values():
            b.close()


def test_restricted_listing_stays_in_memory(remote_app):
    app, fake, reg, data, cache, names, (home, work) = remote_app
    reg = registry.parse({"host": [{"id": "h", "ssh": "fake"}],
                          "dataset": [{"id": "big", "host": "h", "root": str(data), "glob": "*/*/*.edf",
                                       "exclude": ["*Hypnogram*"], "restricted": True}]}, None)
    app = App(reg, backend_factory=lambda host: fake)
    before = snapshot(data, home, work)
    r = wait_ready(app, "limit=5")
    assert r["total"] == len(names) and r["listing"]["state"] == "ready"
    assert not cache.exists() or not list(cache.iterdir())  # nothing on disk
    assert snapshot(data, home, work) == before
    fake.calls.clear()
    assert wait_ready(app, "offset=5&limit=5")["total"] == len(names)
    assert "listing" not in [c[0] for c in fake.calls]  # reused from memory
    # a new process asks again: no disk cache to answer from, and none is read even if one exists
    listing.write_cache(reg.dataset("big"), [], time.time())
    app2 = App(reg, backend_factory=lambda host: fake)
    fake.calls.clear()
    assert wait_ready(app2, "limit=5")["total"] == len(names)
    assert [c[0] for c in fake.calls][0] == "listing"


def test_query_terms_all_match():
    from eegview.sources import item, page
    items = [item(i) for i in ("edf/train/normal/a.edf", "edf/train/abnormal/b.edf", "edf/eval/abnormal/c.edf")]
    assert [i["id"] for i in page(items, "abnormal", 0, 10)["items"]] == [items[1]["id"], items[2]["id"]]
    assert [i["id"] for i in page(items, "EVAL  abnormal", 0, 10)["items"]] == [items[2]["id"]]
    assert [i["id"] for i in page(items, "/normal/", 0, 10)["items"]] == [items[0]["id"]]
    assert page(items, "   ", 0, 10)["total"] == 3
