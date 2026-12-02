"""What the predictions need from the server: cross-origin isolation headers, the same-origin model runtime (the
committed build, served only from its SHA-256 manifest) and the raw-samples endpoint (eegview/server.py,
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
from eegview.runtime import BUILDS, MANIFEST, ROOT, Runtime, load_manifest, read_manifest  # noqa: E402
from eegview.server import App, make_server  # noqa: E402

GLUE = b"export default async function init() {}\n"
WASM = b"\0asm\1\0\0\0"
# a runtime folder with its manifest: base/eegfm_wasm.js is listed with another file's hash (damaged on disk),
# simd/extra.js is on disk but not listed
ON_DISK = {"simd/eegfm_wasm.js": GLUE, "simd/eegfm_wasm_bg.wasm": WASM, "base/eegfm_wasm.js": b"tampered",
           "simd/extra.js": GLUE}
LISTED = {"simd/eegfm_wasm.js": GLUE, "simd/eegfm_wasm_bg.wasm": WASM, "base/eegfm_wasm.js": GLUE,
          "mt/eegfm_wasm.js": GLUE}   # mt/eegfm_wasm.js: listed, missing on disk


def write_runtime(root: Path) -> Path:
    for rel, data in ON_DISK.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    (root / MANIFEST).write_text("".join(f"{hashlib.sha256(d).hexdigest()}  {rel}\n" for rel, d in LISTED.items()))
    return root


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
    rt = write_runtime(tmp_path_factory.mktemp("runtime"))
    app = App(reg, runtime=Runtime(root=rt),
              backend_factory=lambda host: RemoteBackend(host, command=[sys.executable, "-u", "-c", bootstrap()],
                                                         check=None))
    srv = make_server(app, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", rt, fs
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


def test_runtime_served_from_the_package_folder(server):
    base, rt, _ = server
    st, h, body = get(base, "/runtime/simd/eegfm_wasm.js")
    assert st == 200 and body == GLUE and h["Content-Type"].startswith("text/javascript")
    st, h, body = get(base, "/runtime/simd/eegfm_wasm_bg.wasm")
    assert st == 200 and body == WASM and h["Content-Type"] == "application/wasm"


def test_runtime_allowlist_only(server):
    base, *_ = server
    for path in ("/runtime/simd/extra.js", "/runtime/simd/other.js", "/runtime/SHA256SUMS", "/runtime/../server.py",
                 "/runtime/%2e%2e/eegview/server.py", "/runtime/%2e%2e/%2e%2e/runtime.py",
                 "/runtime/https://example.com/x.js", "/runtime/", "/runtime/mt/snippets/x/js/pool.js"):
        st, _, body = get(base, path)
        assert st == 404, path


def test_runtime_damaged_or_missing_refused(server):
    base, *_ = server
    st, _, body = get(base, "/runtime/base/eegfm_wasm.js")
    assert st == 500 and b"does not match its SHA-256" in body and b"tampered" not in body
    st, _, body = get(base, "/runtime/mt/eegfm_wasm.js")
    assert st == 500 and b"missing" in body


def test_manifest_parsing():
    sha = "ab" * 32
    assert read_manifest(f"{sha}  mt/eegfm_wasm.js\n\n") == {"mt/eegfm_wasm.js": sha}
    for bad in (f"{sha}  ../x.js", f"{sha}  /etc/passwd", "abc  x.js", f"{sha} *x.js"):
        with pytest.raises(ValueError):
            read_manifest(bad)


def test_committed_runtime_matches_its_manifest():
    # the built runtime ships in the package: every build's glue and module, each file as listed
    files = load_manifest(ROOT)
    assert {p.split("/")[0] for p in files} == set(BUILDS)
    for b in BUILDS:
        assert f"{b}/eegfm_wasm.js" in files and f"{b}/eegfm_wasm_bg.wasm" in files
    for b in ("mt", "mt-relaxed"):   # the thread pool's worker script, next to the glue
        assert any(p.startswith(f"{b}/snippets/") and p.endswith("/js/pool.js") for p in files)
    on_disk = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()} - {MANIFEST}
    assert on_disk == set(files)
    rt = Runtime()
    for p in files:
        assert hashlib.sha256(rt.get(p)).hexdigest() == files[p]
    assert (ROOT / "mt" / "eegfm_wasm_bg.wasm").read_bytes()[:4] == b"\0asm"


def samples(base, q):
    st, h, body = get(base, "/api/samples?" + q)
    return st, h, body


def test_samples_local(server):
    base, _, fs = server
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
