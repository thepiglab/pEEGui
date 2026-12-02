"""The remote worker: framed requests on stdin, framed replies on stdout (API.md, worker protocol).

Requests run on a small thread pool so tiles compute in parallel; replies carry the request id and may arrive out of
order. The worker lowers its priority, keeps BLAS to two threads, and exits when stdin closes or after 30 idle
minutes. Stray prints go to stderr so they cannot corrupt the frame stream.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

from . import frames  # noqa: E402
from .errors import ServiceError  # noqa: E402

IDLE_EXIT_S = 30 * 60
THREADS = 4


def main(inp=None, out=None, idle_exit_s: float | None = None) -> None:
    from .service import Service

    if idle_exit_s is None:
        idle_exit_s = float(os.environ.get("EEGVIEW_IDLE_EXIT_S") or IDLE_EXIT_S)
    try:
        os.nice(10)
    except (AttributeError, OSError):
        pass
    inp = inp or sys.stdin.buffer
    out = out or sys.stdout.buffer
    sys.stdout = sys.stderr
    service = Service()
    wlock = threading.Lock()
    state = {"last": time.time(), "busy": 0}
    slock = threading.Lock()

    def send(obj: dict, payload: bytes = b"") -> None:
        data = frames.encode(obj, payload)
        with wlock:
            out.write(data)
            out.flush()

    def run(req: dict) -> None:
        rid = req.get("id")
        try:
            result, payload = service.handle(req.get("op"), req.get("dataset") or {}, req.get("args") or {})
            send({"id": rid, "ok": True, "result": result}, payload or b"")
        except ServiceError as e:
            send({"id": rid, "ok": False, "error": str(e), "status": e.status})
        except Exception as e:  # report, never die on one bad request
            traceback.print_exc(file=sys.stderr)
            send({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}", "status": 500})
        finally:
            with slock:
                state["busy"] -= 1
                state["last"] = time.time()

    def watchdog() -> None:
        while True:
            time.sleep(min(30.0, max(0.05, idle_exit_s / 4)))
            with slock:
                idle = state["busy"] == 0 and time.time() - state["last"] > idle_exit_s
            if idle:
                sys.stderr.write("eegview worker: idle, exiting\n")
                sys.stderr.flush()
                os._exit(0)

    threading.Thread(target=watchdog, daemon=True).start()
    pool = ThreadPoolExecutor(THREADS)
    try:
        while True:
            try:
                fr = frames.read(inp)
            except ValueError as e:
                sys.stderr.write(f"eegview worker: bad frame ({e}), exiting\n")
                break
            if fr is None:
                break
            req, _payload = fr
            with slock:
                state["busy"] += 1
                state["last"] = time.time()
            pool.submit(run, req)
    finally:
        pool.shutdown(wait=True)
        try:
            out.flush()
        except Exception:
            pass
