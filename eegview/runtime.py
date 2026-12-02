"""The WebAssembly runtime of the EEG encoders, served from this server's own origin.

The page's predictions run the lab's encoders in a Web Worker. The runtime (a ~0.36 MB .wasm module and its
JavaScript glue, in five builds) is published in the public Hugging Face Space `mkieffer/eeg-encoder-demo` under
`pkg/<build>/`. It is not part of this repository. Worker scripts must come from the page's own origin, and the
multi-threaded builds start their thread pool from files next to the glue, so the server fetches the files once, at a
pinned commit of the Space, checks each against the SHA-256 pinned below, keeps them under the user cache directory
(`$EEGVIEW_CACHE`, default `~/.cache/eegview/`, in `runtime/<commit>/`) and serves them at `/runtime/<build>/...`.

Only the files listed in FILES are ever fetched or served: this is not a proxy.
"""

from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from pathlib import Path

from .errors import NotFound, ServiceError

SPACE = "mkieffer/eeg-encoder-demo"
SPACE_COMMIT = "5f2efd19e8a1a0b65cf2bcb50da64a2e8185eb5d"
SOURCE = f"https://huggingface.co/spaces/{SPACE}/resolve/{SPACE_COMMIT}/pkg/"
POOL = "snippets/eegfm-wasm-2281b387ced82fc5/js/pool.js"

# path under pkg/ -> (bytes, sha256)
FILES = {
    "base/eegfm_wasm.js": (20578, "24b52b391b5c64bf483e8374af2979202b8818197e2a19c9c6fdc2825526cb5d"),
    "base/eegfm_wasm_bg.wasm": (351299, "6eb3d04dac27f78243403e1832fadbd40cc53947a125ebc1ed3a7805c3c73f7a"),
    "simd/eegfm_wasm.js": (20567, "7a83b21fb5b72f83abaa2b73fd0977061d16c3f44d7c0de0c80c7bc857a7f36b"),
    "simd/eegfm_wasm_bg.wasm": (365070, "b0cf5b801330917e58100d3fef48ae326383c377c3b0191fc6639a062ef42206"),
    "relaxed/eegfm_wasm.js": (20574, "b1eff60129352cf903ef6ddbb5bcc1db9d5dc14146e4378cf87bc1b28c8a8789"),
    "relaxed/eegfm_wasm_bg.wasm": (362980, "bf7960591b33abcfa4d97662cbcdeb6a3d6a5e3a9af5dacad8a0ead8b30d3447"),
    "mt/eegfm_wasm.js": (21728, "960bd1263e29b9c352937c9e44c7cfea4be408841371fbb2a5f91f2613cf38c4"),
    "mt/eegfm_wasm_bg.wasm": (366424, "9bd7ede262ce35cf46505db52ff0dd440dd382d8b7c96fc3b61b633f809c6244"),
    f"mt/{POOL}": (2143, "6ce0720f1195f71c5585d8a7b89d3af9138ef397336b557a22a99b663f394e86"),
    "mt-relaxed/eegfm_wasm.js": (21734, "550482893a3f402c32c47ac6e2d95344729fe299fd02e48ec9a57f7f11033a06"),
    "mt-relaxed/eegfm_wasm_bg.wasm": (367067, "bd40fd354ac401fa6a7aaa77625a9575718e0fed89b121f3ca421f95e458a2f1"),
    f"mt-relaxed/{POOL}": (2143, "6ce0720f1195f71c5585d8a7b89d3af9138ef397336b557a22a99b663f394e86"),
}
TIMEOUT_S = 60


class BadDownload(ServiceError):
    status = 502


def cache_root() -> Path:
    base = os.environ.get("EEGVIEW_CACHE")
    return Path(base).expanduser() if base else Path.home() / ".cache" / "eegview"


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "peegui"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return r.read()


class Runtime:
    """get(path) -> bytes of one allowed runtime file, from the disk cache or fetched once and checked.

    fetch(url) -> bytes is replaceable for tests; files maps allowed paths to (size, sha256)."""

    def __init__(self, root: Path | None = None, fetch=_fetch, files: dict | None = None, source: str = SOURCE,
                 commit: str = SPACE_COMMIT):
        self.dir = Path(root) if root is not None else cache_root() / "runtime" / commit
        self.fetch = fetch
        self.files = FILES if files is None else files
        self.source = source
        self._locks: dict = {}
        self._lock = threading.Lock()

    def allowed(self, path: str) -> bool:
        return path in self.files

    def get(self, path: str) -> bytes:
        if not self.allowed(path):
            raise NotFound(f"no runtime file {path!r}")
        size, sha = self.files[path]
        with self._lock:
            lock = self._locks.setdefault(path, threading.Lock())
        with lock:
            p = self.dir / path
            if p.is_file():
                data = p.read_bytes()
                if hashlib.sha256(data).hexdigest() == sha:
                    return data
                p.unlink(missing_ok=True)  # damaged on disk: fetch again
            try:
                data = self.fetch(self.source + path)
            except Exception as e:
                raise BadDownload(f"the model runtime could not be fetched from Hugging Face ({type(e).__name__}: "
                                  f"{e}); predictions need it once, then it is kept on this computer")
            got = hashlib.sha256(data).hexdigest()
            if got != sha or len(data) != size:
                raise BadDownload(f"the model runtime file {path} does not match the published file "
                                  f"(sha256 {got[:12]}..., expected {sha[:12]}...), so it was not used")
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + f".part{os.getpid()}")
            tmp.write_bytes(data)
            os.replace(tmp, p)
            return data


__all__ = ["Runtime", "FILES", "SPACE", "SPACE_COMMIT", "BadDownload", "cache_root"]
