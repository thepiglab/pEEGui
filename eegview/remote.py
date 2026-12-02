"""Local side of the remote worker: start it through an already-open ssh master, send it the service source,
exchange frames.

Rules (they keep a dead connection from turning into repeated logins):
- the ssh command can only ride an existing master: ControlMaster=no, BatchMode, ProxyCommand=/usr/bin/false and
  every authentication method off, so with no master it fails instead of connecting;
- before every spawn `ssh -O check <alias>` must succeed, otherwise the request fails with an "offline" error (503)
  and nothing is started;
- at most one spawn attempt per incoming request, and never a reconnect loop: a worker that dies stays dead until
  the next request finds a fresh successful check.
"""

from __future__ import annotations

import base64
import importlib.util
import itertools
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import zlib
from collections import deque

from . import WORKER_MODULES, frames
from .errors import Offline, ServiceError

DEFAULT_TIMEOUT_S = 120.0
SSH_OPTIONS = ["-o", "ControlMaster=no", "-o", "BatchMode=yes", "-o", "ProxyCommand=/usr/bin/false",
               "-o", "PubkeyAuthentication=no", "-o", "KbdInteractiveAuthentication=no",
               "-o", "PasswordAuthentication=no", "-o", "GSSAPIAuthentication=no",
               "-o", "HostbasedAuthentication=no"]

# Stage 1, run by `python -u -c`: read the boot frame (module sources, zlib-compressed JSON), install an in-memory
# importer, start the worker. Nothing is written to disk.
_STAGE1 = r'''
import sys, os, json, struct, zlib, importlib.abc, importlib.util
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
          "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k, "2")
inp = sys.stdin.buffer
def rd(n):
    b = b""
    while len(b) < n:
        c = inp.read(n - len(b))
        if not c:
            raise SystemExit(0)
        b += c
    return b
n, m = struct.unpack("<II", rd(8))
hdr = json.loads(rd(n).decode())
mods = json.loads(zlib.decompress(rd(m)).decode())
class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name in mods:
            return importlib.util.spec_from_loader(name, self, is_package=bool(mods[name][0]))
        return None
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        pkg, src = mods[module.__name__]
        fn = "<eegview>/" + module.__name__.replace(".", "/") + ("/__init__" if pkg else "") + ".py"
        exec(compile(src, fn, "exec"), module.__dict__)
sys.meta_path.insert(0, _Finder())
import eegview.worker
eegview.worker.main()
'''


def bootstrap() -> str:
    """One line of Python with no single quotes, for `python -u -c '<this>'`."""
    b64 = base64.b64encode(zlib.compress(_STAGE1.encode(), 9)).decode()
    return f'import base64,zlib;exec(zlib.decompress(base64.b64decode("{b64}")))'


def module_sources() -> dict:
    """{module name: [is_package, source]} of the worker-side modules, read from this package's files."""
    out = {}
    for name, is_pkg in WORKER_MODULES.items():
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"cannot find worker module {name}")
        with open(spec.origin, "r", encoding="utf-8") as f:
            out[name] = [is_pkg, f.read()]
    return out


def boot_frame() -> bytes:
    mods = module_sources()
    payload = zlib.compress(json.dumps(mods).encode("utf-8"), 6)
    return frames.encode({"boot": 1, "modules": len(mods)}, payload)


def ssh_command(alias: str, python: str = "python3") -> list:
    remote = f"{shlex.quote(python)} -u -c {shlex.quote(bootstrap())}"
    return ["ssh", *SSH_OPTIONS, alias, remote]


def check_command(alias: str) -> list:
    return ["ssh", "-o", "BatchMode=yes", "-O", "check", alias]


class _Pending:
    __slots__ = ("event", "reply", "payload")

    def __init__(self):
        self.event = threading.Event()
        self.reply = None
        self.payload = b""


class RemoteBackend:
    """Requests to one host's worker. `command` and `check` can be injected (tests use a local subprocess:
    command=[sys.executable, "-u", "-c", bootstrap()], check=None or a list that exits 0)."""

    def __init__(self, host: dict, command: list | None = None, check: list | None | bool = True,
                 timeout: float = DEFAULT_TIMEOUT_S, check_cache_s: float = 3.0):
        self.host = host
        self.id = host.get("id", host.get("ssh", "?"))
        self.alias = host.get("ssh") or self.id
        self.python = host.get("python") or "python3"
        self.command = command or ssh_command(self.alias, self.python)
        if check is True:
            self.check_cmd = check_command(self.alias)
        else:
            self.check_cmd = check or None
        self.timeout = timeout
        self.check_cache_s = check_cache_s
        self._proc = None
        self._spawn_lock = threading.Lock()
        self._wlock = threading.Lock()
        self._plock = threading.Lock()
        self._pending: dict = {}
        self._ids = itertools.count(1)
        self._stderr = deque(maxlen=50)
        self._check_t = 0.0
        self._check_ok = False
        self.spawns = 0
        self.checks = 0

    # -- connection state --
    def offline_message(self) -> str:
        return f"ssh connection to {self.alias} is not open: run `ssh {self.alias}` in a terminal"

    def check(self, use_cache: bool = False) -> bool:
        """`ssh -O check <alias>`: does the master connection exist? Only asks the local control socket."""
        if self.check_cmd is None:
            return True
        now = time.time()
        if use_cache and now - self._check_t < self.check_cache_s:
            return self._check_ok
        self.checks += 1
        try:
            r = subprocess.run(self.check_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=10)
            ok = r.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        self._check_t, self._check_ok = time.time(), ok
        return ok

    def status(self) -> tuple:
        if self.alive():
            return "ok", ""
        return ("ok", "") if self.check(use_cache=True) else ("offline", self.offline_message())

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _ensure(self) -> None:
        """Start the worker if it is not running: one fresh `-O check`, then one spawn. Never retries."""
        if self.alive():
            return
        with self._spawn_lock:
            if self.alive():
                return
            if not self.check(use_cache=False):
                raise Offline(self.offline_message())
            self._spawn()

    def _spawn(self) -> None:
        self.spawns += 1
        self._fail_all("worker restarted")
        env = dict(os.environ)
        try:
            proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, bufsize=0, env=env)
        except OSError as e:
            raise ServiceError(f"could not start the worker for {self.id}: {e}", 503)
        self._proc = proc
        threading.Thread(target=self._read_loop, args=(proc,), daemon=True).start()
        threading.Thread(target=self._stderr_loop, args=(proc,), daemon=True).start()
        try:
            with self._wlock:
                proc.stdin.write(boot_frame())
                proc.stdin.flush()
        except (BrokenPipeError, OSError):
            raise ServiceError(self._dead_message("could not start the worker"), 503)

    def _dead_message(self, what: str) -> str:
        tail = " | ".join(list(self._stderr)[-5:])
        return f"{what} on {self.id}" + (f": {tail}" if tail else "")

    def _stderr_loop(self, proc) -> None:
        for line in iter(proc.stderr.readline, b""):
            s = line.decode("utf-8", "replace").rstrip()
            if s:
                self._stderr.append(s)
                sys.stderr.write(f"[{self.id}] {s}\n")

    def _read_loop(self, proc) -> None:
        try:
            while True:
                fr = frames.read(proc.stdout)
                if fr is None:
                    break
                reply, payload = fr
                with self._plock:
                    p = self._pending.pop(reply.get("id"), None)
                if p is not None:
                    p.reply, p.payload = reply, payload
                    p.event.set()
        except Exception as e:
            self._stderr.append(f"bad reply stream: {e}")
        finally:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            proc.eegview_dead = True  # set before failing the pending requests (see request())
            if self._proc is proc:
                self._fail_all(self._dead_message("the worker exited"))

    def _fail_all(self, message: str) -> None:
        with self._plock:
            pend, self._pending = self._pending, {}
        for p in pend.values():
            p.reply = {"ok": False, "error": message, "status": 503}
            p.event.set()

    # -- requests --
    def request(self, op: str, dataset: dict, args: dict | None = None, timeout: float | None = None) -> tuple:
        self._ensure()
        rid = next(self._ids)
        p = _Pending()
        with self._plock:
            self._pending[rid] = p
        proc = self._proc
        try:
            data = frames.encode({"id": rid, "op": op, "dataset": dataset, "args": args or {}})
            with self._wlock:
                proc.stdin.write(data)
                proc.stdin.flush()
        except (BrokenPipeError, OSError, AttributeError):
            with self._plock:
                self._pending.pop(rid, None)
            raise ServiceError(self._dead_message("the worker is not running"), 503)
        if getattr(proc, "eegview_dead", False):  # the reader finished before this request was registered
            with self._plock:
                self._pending.pop(rid, None)
            raise ServiceError(self._dead_message("the worker exited"), 503)
        t = self.timeout if timeout is None else timeout
        if not p.event.wait(t):
            with self._plock:
                self._pending.pop(rid, None)
            raise ServiceError(f"request {op} to {self.id} timed out after {t:g} s", 504)
        r = p.reply
        if not r.get("ok"):
            raise ServiceError(r.get("error", "worker error"), int(r.get("status", 500)))
        return r.get("result") or {}, p.payload

    def handle(self, op: str, entry: dict, args: dict | None = None, timeout: float | None = None) -> tuple:
        return self.request(op, entry, args, timeout=timeout)

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
        self._fail_all("worker closed")
