"""Local HTTP server (stdlib only): the page from the package's web/ folder at /, the API (API.md) under /api/.

    peegui [--port 8772] [--registry PATH] [--open]      (or: python -m eegview ...)
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

from . import tiles
from .cache import LRU
from .errors import BadRequest, NotFound, ServiceError
from .listing import Listings
from .registry import Registry, RegistryError
from .registry import load as load_registry
from .remote import RemoteBackend
from .runtime import Runtime
from .service import Service, raw_array

WEB = Path(__file__).resolve().parent / "web"
DEFAULT_PORT = 8772
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
        ".json": "application/json", ".wasm": "application/wasm", ".map": "application/json",
        ".png": "image/png", ".ico": "image/x-icon", ".txt": "text/plain; charset=utf-8", ".woff2": "font/woff2",
        ".webmanifest": "application/manifest+json"}
# Replies that do not change while the server runs.
REMOTE_CACHED_OPS = ("tile", "recording", "annotations", "measures", "trends")
REMOTE_CACHE_BYTES = 512 * 1024 * 1024
DEFAULT_MODEL = {"id": "default", "name": "eegfm base preset", "builtin": True}
# /api/samples (the predictions' raw input): at most this long a span, this many channels and values per request.
SAMPLES_MAX_S = 900.0
SAMPLES_MAX_CHANNELS = 256
SAMPLES_MAX_VALUES = 1 << 24
# Every reply: the page is cross-origin isolated, so the models' WebAssembly runtime can use threads
# (SharedArrayBuffer). Everything the page loads is same-origin, and its fetches from Hugging Face use CORS.
ISOLATION_HEADERS = (("Cross-Origin-Opener-Policy", "same-origin"), ("Cross-Origin-Embedder-Policy", "require-corp"),
                     ("Cross-Origin-Resource-Policy", "same-origin"))


class LocalBackend:
    def __init__(self, service: Service):
        self.service = service

    def handle(self, op: str, entry: dict, args: dict | None = None) -> tuple:
        return self.service.handle(op, entry, args or {})

    def status(self) -> tuple:
        return "ok", ""


def _clean(obj):
    """JSON-safe copy (NaN/inf -> null)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "tolist"):
        return _clean(obj.tolist())
    return obj


class App:
    def __init__(self, registry: Registry, service: Service | None = None, backend_factory=None, web: Path = WEB,
                 runtime: Runtime | None = None):
        self.registry = registry
        self.runtime = runtime or Runtime()
        self.service = service or Service()
        self.local = LocalBackend(self.service)
        self.backend_factory = backend_factory or (lambda host: RemoteBackend(host))
        self.remotes: dict = {}
        self.web = Path(web)
        self.model_lock = threading.Lock()
        self.model_cache = LRU(max_items=64)
        self.remote_cache = LRU(max_bytes=REMOTE_CACHE_BYTES)
        self._rlock = threading.Lock()
        self.listings = Listings(self.backend, self.worker_entry, self.service)

    # -- datasets --
    def entry(self, ds_id: str | None) -> dict:
        if not ds_id:
            raise BadRequest("missing argument 'ds'")
        e = self.registry.dataset(ds_id)
        if e is None:
            raise NotFound(f"unknown dataset {ds_id!r}")
        return e

    def worker_entry(self, entry: dict) -> dict:
        """What the service sees: the registry entry without the local-only host binding."""
        return {k: v for k, v in entry.items() if k != "host"}

    def backend(self, entry: dict):
        h = entry.get("host")
        if not h:
            return self.local
        with self._rlock:
            if h not in self.remotes:
                self.remotes[h] = self.backend_factory(self.registry.hosts[h])
            return self.remotes[h]

    def call(self, entry: dict, op: str, args: dict) -> tuple:
        if not entry.get("host") or op not in REMOTE_CACHED_OPS:
            return self.backend(entry).handle(op, self.worker_entry(entry), args)
        # A remote reply costs a round trip, so keep it here too: panning back over a stretch already seen, or
        # reopening a recording, then needs nothing from the remote machine.
        key = (entry["id"], op, tuple(sorted((k, str(v)) for k, v in args.items())))
        return self.remote_cache.get_or_compute(key, lambda: self.remote_call(entry, op, args))

    def remote_call(self, entry: dict, op: str, args: dict) -> tuple:
        if op != "tile":
            return self.backend(entry).handle(op, self.worker_entry(entry), args)
        # Tiles cross the ssh link as deflated float16 and are widened here to the float32 of the HTTP API.
        result, payload = self.backend(entry).handle(op, self.worker_entry(entry), dict(args, wire=tiles.WIRE))
        if result.get("wire") == tiles.WIRE:
            payload = tiles.unpack_wire(result, payload)
            result = {k: v for k, v in result.items() if k != "wire"}
        return result, payload

    def datasets(self) -> dict:
        out = []
        for e in self.registry.datasets:
            if e.get("host"):
                st, note = self.backend(e).status()
                where = e["host"]
            else:
                where = "local"
                try:
                    st, note = self.service.source(self.worker_entry(e)).status()
                except ServiceError as ex:
                    st, note = "offline", str(ex)
            out.append({"id": e["id"], "name": e.get("name", e["id"]), "where": where, "format": e.get("format"),
                        "annotations": list(e.get("annotations") or []), "status": st, "note": note,
                        "line_freq": e.get("line_freq"), "restricted": bool(e.get("restricted"))})
        return {"datasets": out, "registry": self.registry.path}

    # -- models --
    def _model_module(self):
        from . import model  # optional overlay: needs eegfm and torch, which it imports lazily
        return model

    def _model_support(self) -> tuple:
        """(module, None) when the model overlay can run, else (None, one sentence saying why not)."""
        try:
            mod = self._model_module()
            ok, why = mod.available()
        except Exception as e:
            return None, f"The model overlay is unavailable: {type(e).__name__}: {e}."
        return (mod, None) if ok else (None, why)

    def models(self) -> dict:
        mod, why = self._model_support()
        if mod is None:
            return {"models": [], "available": False, "why": why}
        if not self.registry.models:
            return {"models": [], "available": True}
        try:
            return {"models": mod.list_models([dict(m) for m in self.registry.models]), "available": True}
        except Exception as e:
            note = f"model support unavailable: {type(e).__name__}: {e}"
            return {"models": [{"id": m["id"], "name": m.get("name", m["id"]), "weights": False, "note": note}
                               for m in self.registry.models], "available": True}

    def model_entry(self, mid: str) -> dict:
        m = self.registry.model(mid)
        if m is None and mid == "default":
            return dict(DEFAULT_MODEL)
        if m is None:
            raise NotFound(f"unknown model {mid!r}")
        return dict(m)

    def model_run(self, q: dict) -> dict:
        mod, why = self._model_support()
        if mod is None:
            raise BadRequest(why)
        entry = self.entry(q.get("ds"))
        rid = q.get("rec")
        if not rid:
            raise BadRequest("missing argument 'rec'")
        mid = q.get("model") or "default"
        try:
            t0 = float(q.get("t0", "0"))
        except ValueError:
            raise BadRequest("t0 must be a number")
        if not math.isfinite(t0) or t0 < 0:
            raise BadRequest("t0 must be a finite number >= 0")
        ment = self.model_entry(mid)
        key = (entry["id"], rid, mid, round(t0, 6))
        hit = self.model_cache.get(key)
        if hit is not None:
            return hit
        try:
            plan = mod.read_plan(ment)
        except Exception as e:
            raise BadRequest(f"model {mid}: {type(e).__name__}: {e}")
        window, pad = float(plan["window_s"]), float(plan.get("pad_s", 0.0))
        info, _ = self.call(entry, "recording", {"rec": rid})
        dur = float(info["duration_s"])
        if t0 >= dur:
            raise BadRequest(f"t0 is past the end of the recording ({dur:g} s)")
        a, b = max(0.0, t0 - pad), min(dur, t0 + window + pad)
        res, payload = self.call(entry, "raw", {"rec": rid, "t0": a, "t1": b, "kinds": ["eeg"]})
        raw = raw_array(res, payload)
        if raw.shape[0] == 0:
            raise BadRequest("the recording has no EEG channels")
        line = float(entry.get("line_freq") or 60.0)
        with self.model_lock:
            t = time.time()
            try:
                out = mod.run(ment, raw, float(res["fs"]), list(res["names"]), t0 - float(res["t0"]), line)
            except Exception as e:
                traceback.print_exc()
                raise BadRequest(f"model {mid} failed: {type(e).__name__}: {e}")
            out = dict(out)
            out.setdefault("elapsed_ms", int(round((time.time() - t) * 1000)))
        out["model"] = mid
        out["t0"] = t0
        out = _clean(out)
        self.model_cache.put(key, out)
        return out

    # -- predictions --
    def samples(self, q: dict) -> tuple:
        """(header, float32 bytes) of the as-recorded samples of named channels over [t0, t1) (API.md)."""
        entry = self.entry(q.get("ds"))
        rid = q.get("rec")
        if not rid:
            raise BadRequest("missing argument 'rec'")
        names = [n for n in str(q.get("channels") or "").split(",") if n]
        if not names:
            raise BadRequest("missing argument 'channels' (recorded channel labels, comma separated)")
        if len(names) > SAMPLES_MAX_CHANNELS:
            raise BadRequest(f"at most {SAMPLES_MAX_CHANNELS} channels per request")
        try:
            t0, t1 = float(q.get("t0", "")), float(q.get("t1", ""))
        except ValueError:
            raise BadRequest("t0 and t1 must be numbers")
        if not (math.isfinite(t0) and math.isfinite(t1)) or t0 < 0 or t1 <= t0:
            raise BadRequest("t0 and t1 must be finite with 0 <= t0 < t1")
        if t1 - t0 > SAMPLES_MAX_S:
            raise BadRequest(f"at most {SAMPLES_MAX_S:g} s per request")
        info, _ = self.call(entry, "recording", {"rec": rid})
        fs = float(info["fs"])
        if len(names) * (t1 - t0) * fs > SAMPLES_MAX_VALUES:
            raise BadRequest(f"at most {SAMPLES_MAX_VALUES} sample values per request; ask for a shorter span")
        res, payload = self.call(entry, "raw", {"rec": rid, "t0": t0, "t1": t1, "channels": names})
        head = {k: res[k] for k in ("names", "units", "fs", "t0", "n", "channels", "duration_s")}
        return head, payload

    # -- routing --
    def api(self, path: str, q: dict) -> tuple:
        """(status, content type, body bytes) for /api/<path>."""
        if path == "datasets":
            return self._json(self.datasets())
        if path == "models":
            return self._json(self.models())
        if path == "model/run":
            return self._json(self.model_run(q))
        if path == "samples":
            head, payload = self.samples(q)
            return 200, "application/octet-stream", tiles.encode(head, np.frombuffer(payload, "<f4"))
        if path == "recordings":
            entry = self.entry(q.get("ds"))
            try:
                offset, limit = int(q.get("offset") or 0), int(q.get("limit") or 200)
            except ValueError:
                raise BadRequest("offset and limit must be integers")
            refresh = str(q.get("refresh", "")).lower() in ("1", "true", "yes")
            return self._json(self.listings.recordings(entry, q.get("q") or None, offset, limit, refresh))
        if path in ("recording", "annotations", "tile", "ping", "measures", "trends"):
            entry = self.entry(q.get("ds")) if path != "ping" or q.get("ds") else {"id": "synthetic",
                                                                                    "format": "synthetic"}
            args = dict(q)
            args.pop("ds", None)
            result, payload = self.call(entry, path, args)
            if path == "tile":
                return 200, "application/octet-stream", payload
            return self._json(result)
        raise NotFound(f"no API endpoint /api/{path}")

    @staticmethod
    def _json(obj, status: int = 200) -> tuple:
        return status, "application/json", json.dumps(_clean(obj), separators=(",", ":")).encode("utf-8")

    def runtime_file(self, path: str) -> tuple:
        rel = unquote(path)
        data = self.runtime.get(rel)
        ctype = MIME.get(Path(rel).suffix.lower(), "application/octet-stream")
        return 200, ctype, data

    def static(self, path: str) -> tuple | None:
        rel = unquote(path).lstrip("/") or "index.html"
        base = self.web.resolve()
        p = (base / rel).resolve()
        if base != p and base not in p.parents:
            return None
        if p.is_dir():
            p = p / "index.html"
        if not p.is_file():
            return None
        ctype = MIME.get(p.suffix.lower()) or mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        return 200, ctype, p.read_bytes()


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "eegview/0.1"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if os.environ.get("EEGVIEW_LOG"):
                sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

        def _send(self, status: int, ctype: str, body: bytes, store: bool = True) -> None:
            """store=False (every /api/ reply) keeps the browser from writing the reply to its disk cache: signal
            tiles and annotations of a restricted dataset must not end up on this machine's disk."""
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache" if store else "no-store")
            for k, v in ISOLATION_HEADERS:
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path.startswith("/api/"):
                    q = {k: v[-1] for k, v in parse_qs(u.query, keep_blank_values=True).items()}
                    status, ctype, body = app.api(u.path[len("/api/"):].strip("/"), q)
                    self._send(status, ctype, body, store=False)
                    return
                if u.path.startswith("/runtime/"):
                    self._send(*app.runtime_file(u.path[len("/runtime/"):]))
                    return
                r = app.static(u.path)
                if r is None:
                    self._send(404, "text/plain; charset=utf-8", b"not found")
                else:
                    self._send(*r)
            except ServiceError as e:
                self._send(e.status, "application/json", json.dumps({"error": str(e)}).encode(), store=False)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                traceback.print_exc()
                try:
                    self._send(500, "application/json", json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())
                except Exception:
                    pass

    return Handler


class _Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # A browser that drops a kept-alive connection (on reload, say) is not an error worth a traceback.
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def make_server(app: App, port: int = DEFAULT_PORT, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    srv = _Server((host, port), make_handler(app))
    srv.daemon_threads = True
    return srv


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="peegui", description="EEG recording viewer: local server")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--registry", default=None, help="datasets.toml (default: $EEGVIEW_REGISTRY, "
                                                     "./datasets.toml, ~/.config/eegview/datasets.toml)")
    ap.add_argument("--open", action="store_true", help="open the page in a browser")
    a = ap.parse_args(argv)
    try:
        reg = load_registry(a.registry)
    except RegistryError as e:
        sys.exit(f"eegview: {e}")
    app = App(reg)
    srv = make_server(app, a.port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    n = len(reg.datasets)
    print(f"eegview: {url}  ({n} dataset{'s' if n != 1 else ''}; registry: {reg.path or 'none, built-ins only'})",
          flush=True)
    if a.open:
        import webbrowser
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        for r in app.remotes.values():
            r.close()
