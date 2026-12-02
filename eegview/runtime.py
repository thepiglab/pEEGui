"""The WebAssembly runtime of the EEG encoders, served from this server's own origin.

The page's predictions run the lab's encoders in a Web Worker. The runtime (a ~0.36 MB .wasm module and its
JavaScript glue, in five builds) is built from `runtime/` at the repository root by `runtime/build-wasm.sh` and
committed in this package under `web/runtime/<build>/`, so no Rust toolchain is needed to run the viewer. The build
also writes `web/runtime/SHA256SUMS`, the list of its files with their SHA-256.

Only the files listed in SHA256SUMS are served, at `/runtime/<build>/...`, and each is checked against its SHA-256
before it is first served: this is not a file server for the folder.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

from .errors import NotFound, ServiceError

ROOT = Path(__file__).resolve().parent / "web" / "runtime"
MANIFEST = "SHA256SUMS"
BUILDS = ("base", "simd", "relaxed", "mt", "mt-relaxed")


class DamagedRuntime(ServiceError):
    status = 500


def read_manifest(text: str) -> dict:
    """SHA256SUMS (`sha256sum` format: '<hex>  <path>' per line) -> {path: sha256}."""
    files = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        sha, _, path = line.partition("  ")
        path = path.strip()
        if len(sha) != 64 or not path or path.startswith(("/", "*")) or ".." in path.split("/"):
            raise ValueError(f"bad line in {MANIFEST}: {line!r}")
        files[path] = sha.lower()
    return files


def load_manifest(root: Path = ROOT) -> dict:
    p = Path(root) / MANIFEST
    return read_manifest(p.read_text("utf-8")) if p.is_file() else {}


class Runtime:
    """get(path) -> bytes of one listed runtime file, checked against its SHA-256 (then kept in memory).

    root: the folder of the builds; files: {path: sha256}, default the root's SHA256SUMS."""

    def __init__(self, root: Path | None = None, files: dict | None = None):
        self.dir = Path(root) if root is not None else ROOT
        self.files = load_manifest(self.dir) if files is None else files
        self._data: dict = {}
        self._lock = threading.Lock()

    def allowed(self, path: str) -> bool:
        return path in self.files

    def get(self, path: str) -> bytes:
        if not self.allowed(path):
            raise NotFound(f"no runtime file {path!r}")
        with self._lock:
            data = self._data.get(path)
        if data is not None:
            return data
        p = self.dir / path
        try:
            data = p.read_bytes()
        except OSError:
            raise DamagedRuntime(f"the model runtime file {path} is missing from this installation; reinstall, or "
                                 f"rebuild it with runtime/build-wasm.sh")
        got = hashlib.sha256(data).hexdigest()
        if got != self.files[path]:
            raise DamagedRuntime(f"the model runtime file {path} does not match its SHA-256 (sha256 {got[:12]}..., "
                                 f"expected {self.files[path][:12]}...), so it was not used")
        with self._lock:
            self._data[path] = data
        return data


__all__ = ["Runtime", "ROOT", "MANIFEST", "BUILDS", "DamagedRuntime", "read_manifest", "load_manifest"]
