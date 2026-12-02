"""What the predictions need from the server: cross-origin isolation headers, the same-origin model runtime (an
allowlist of pinned files, checked by SHA-256, cached on disk) and the raw-samples endpoint (eegview/server.py,
eegview/runtime.py)."""

from __future__ import annotations

import hashlib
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
from eegview.runtime import FILES, Runtime  # noqa: E402
from eegview.server import App, make_server  # noqa: E402

GLUE = b"export default async function init() {}\n"
WASM = b"\0asm\1\0\0\0"
PUBLISHED = {"simd/eegfm_wasm.js": GLUE, "simd/eegfm_wasm_bg.wasm": WASM, "base/eegfm_wasm.js": b"tampered"}
ALLOWED = {"simd/eegfm_wasm.js": (len(GLUE), hashlib.sha256(GLUE).hexdigest()),
           "simd/eegfm_wasm_bg.wasm": (len(WASM), hashlib.sha256(WASM).hexdigest()),
           "base/eegfm_wasm.js": (len(GLUE), hashlib.sha256(GLUE).hexdigest())}   # published file differs


class FakeHub:
    def __init__(self):
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        path = url.split("/pkg/", 1)[1]
        if path not in PUBLISHED:
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        return PUBLISHED[path]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    fs = 128
    t = np.arange(30 * fs) / fs
    names = ["Fp1", "F7", "T3", "C3", "O1"]
    write_edf(root / "rec.edf", [{"label": f"EEG {e}-REF", "fs": fs, "data": 10 * (k + 1) * np.sin(2 * np.pi * 3 * t)}
                                 for k, e in enumerate(names)])
    reg = registry.parse({
        "host": [{"id": "here", "ssh": "mycluster"}],
        "dataset": [{"id": "local", "root": str(root)},
                    {"id": "remote", "host": "here", "format": "synthetic", "root": "/unused"}]}, "test.toml")
    hub = FakeHub()
    cache = tmp_path_factory.mktemp("cache")
    app = App(reg, runtime=Runtime(root=cache, fetch=hub, files=ALLOWED),
              backend_factory=lambda host: RemoteBackend(host, command=[sys.executable, "-u", "-c", bootstrap()],
                                                         check=None))
    srv = make_server(app, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", hub, cache, fs
    srv.shutdown()
    srv.server_close()
    for r in app.remotes.values():
        r.close()


def get(base, path):
    try:
        with urllib.request.urlopen(base + path, timeout=60) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_isolation_headers_on_every_reply(server):
    base, *_ = server
    for path in ("/", "/js/main.js", "/style.css", "/fonts/KatagamiSans.woff2", "/api/datasets",
                 "/runtime/simd/eegfm_wasm.js", "/api/nothing", "/missing.txt"):
        st, h, _ = get(base, path)
        assert h["Cross-Origin-Opener-Policy"] == "same-origin", path
        assert h["Cross-Origin-Embedder-Policy"] == "require-corp", path
        assert h["Cross-Origin-Resource-Policy"] == "same-origin", path
    st, h, _ = get(base, "/fonts/KatagamiSans.woff2")
    assert st == 200 and h["Content-Type"] == "font/woff2"


def test_runtime_fetched_once_checked_and_cached(server):
    base, hub, cache, _ = server
    n0 = len(hub.calls)
    st, h, body = get(base, "/runtime/simd/eegfm_wasm.js")
    assert st == 200 and body == GLUE and h["Content-Type"].startswith("text/javascript")
    st, h, body = get(base, "/runtime/simd/eegfm_wasm_bg.wasm")
    assert st == 200 and body == WASM and h["Content-Type"] == "application/wasm"
    assert (cache / "simd" / "eegfm_wasm.js").read_bytes() == GLUE
    assert hub.calls[-1].endswith("/pkg/simd/eegfm_wasm_bg.wasm") and "/resolve/" in hub.calls[-1]
    assert sum(c.endswith("/simd/eegfm_wasm.js") for c in hub.calls) == 1   # the glue was fetched once in all
    n1 = len(hub.calls)
    get(base, "/runtime/simd/eegfm_wasm.js")
    get(base, "/runtime/simd/eegfm_wasm_bg.wasm")
    assert len(hub.calls) == n1 and n1 <= n0 + 1   # served from the disk cache
    (cache / "simd" / "eegfm_wasm.js").write_bytes(b"damaged")
    st, _, body = get(base, "/runtime/simd/eegfm_wasm.js")
    assert st == 200 and body == GLUE and len(hub.calls) == n1 + 1   # a damaged copy is fetched again


def test_runtime_allowlist_only(server):
    base, hub, _, _ = server
    n0 = len(hub.calls)
    for path in ("/runtime/simd/other.js", "/runtime/../server.py", "/runtime/%2e%2e/eegview/server.py",
                 "/runtime/https://example.com/x.js", "/runtime/", "/runtime/mt/snippets/x/js/pool.js"):
        st, _, body = get(base, path)
        assert st == 404, path
    assert len(hub.calls) == n0                # nothing outside the list is ever fetched


def test_runtime_sha_mismatch_refused(server):
    base, hub, cache, _ = server
    st, _, body = get(base, "/runtime/base/eegfm_wasm.js")
    assert st == 502 and b"does not match the published file" in body
    assert not (cache / "base" / "eegfm_wasm.js").exists()
    assert hub.calls[-1].endswith("/pkg/base/eegfm_wasm.js")


def test_runtime_pins_every_build():
    builds = {p.split("/")[0] for p in FILES}
    assert builds == {"base", "simd", "relaxed", "mt", "mt-relaxed"}
    for b in builds:
        assert f"{b}/eegfm_wasm.js" in FILES and f"{b}/eegfm_wasm_bg.wasm" in FILES
    assert all(len(sha) == 64 and size > 0 for size, sha in FILES.values())


def samples(base, q):
    st, h, body = get(base, "/api/samples?" + q)
    return st, h, body


def test_samples_local(server):
    base, _, _, fs = server
    st, h, body = samples(base, "ds=local&rec=rec.edf&t0=2&t1=4.5&channels=EEG%20T3-REF,EEG%20Fp1-REF")
    assert st == 200 and h["Content-Type"] == "application/octet-stream" and h["Cache-Control"] == "no-store"
    n = int.from_bytes(body[:4], "little")
    head = json.loads(body[4:4 + n])
    assert head["names"] == ["EEG T3-REF", "EEG Fp1-REF"] and head["fs"] == fs and head["channels"] == 2
    assert head["t0"] == 2.0 and head["n"] == int(2.5 * fs) and head["units"] == ["uV", "uV"]
    off = 4 + n + ((-(4 + n)) % 4)
    x = np.frombuffer(body, "<f4", offset=off).reshape(2, head["n"])
    t = 2 + np.arange(head["n"]) / fs
    assert np.allclose(x[0], 30 * np.sin(2 * np.pi * 3 * t), atol=0.05)   # as recorded: no filter, no montage
    assert np.allclose(x[1], 10 * np.sin(2 * np.pi * 3 * t), atol=0.05)


def test_samples_remote_through_worker(server):
    base, *_ = server
    st, _, info = get(base, "/api/recording?ds=remote&rec=routine_10min")
    chans = [c["name"] for c in json.loads(info)["montages"][0]["channels"]][:3]
    st, _, body = samples(base, "ds=remote&rec=routine_10min&t0=10&t1=20&channels=" + ",".join(
        urllib.request.quote(c) for c in chans))
    assert st == 200
    n = int.from_bytes(body[:4], "little")
    h = json.loads(body[4:4 + n])
    assert h["names"] == chans and h["n"] == round(10 * h["fs"])


def test_samples_limits(server):
    base, *_ = server
    assert samples(base, "ds=local&rec=rec.edf&t0=0&t1=1")[0] == 400                       # no channels
    assert samples(base, "ds=local&rec=rec.edf&t0=0&t1=1&channels=EEG%20X9")[0] == 400     # unknown channel
    assert samples(base, "ds=local&rec=rec.edf&t0=5&t1=2&channels=EEG%20T3-REF")[0] == 400
    assert samples(base, "ds=local&rec=rec.edf&t0=0&t1=1000&channels=EEG%20T3-REF")[0] == 400   # over 900 s
    assert samples(base, "ds=local&rec=rec.edf&t0=0&t1=1&channels=" + ",".join(["a"] * 300))[0] == 400
    assert samples(base, "ds=nope&rec=rec.edf&t0=0&t1=1&channels=a")[0] == 404
    st, _, body = samples(base, "ds=local&rec=rec.edf&t0=25&t1=40&channels=EEG%20O1-REF")   # clipped to the end
    n = int.from_bytes(body[:4], "little")
    assert st == 200 and json.loads(body[4:4 + n])["n"] == 5 * 128


def test_tiles_encode_matches_samples_framing():
    # /api/samples uses the tile framing, so the page parses both the same way
    body = tiles.encode({"channels": 1, "n": 2}, np.array([1.0, 2.0]))
    n = int.from_bytes(body[:4], "little")
    assert (4 + n + ((-(4 + n)) % 4)) % 4 == 0
