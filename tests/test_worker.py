"""Worker protocol end to end through a local subprocess (the same bootstrap and frames ssh would carry)."""

from __future__ import annotations

import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eegview import frames, tiles  # noqa: E402
from eegview.errors import Offline, ServiceError  # noqa: E402
from eegview.remote import RemoteBackend, boot_frame, bootstrap, check_command, ssh_command  # noqa: E402
from eegview.synthetic import ENTRY  # noqa: E402

LOCAL = [sys.executable, "-u", "-c", bootstrap()]
FAIL = [sys.executable, "-c", "raise SystemExit(1)"]
OK = [sys.executable, "-c", "pass"]


def backend(**kw):
    kw.setdefault("command", LOCAL)
    kw.setdefault("check", None)
    return RemoteBackend({"id": "local", "ssh": "mycluster"}, **kw)


def spawn(env=None):
    import os
    e = dict(os.environ, **(env or {}))
    p = subprocess.Popen(LOCAL, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e,
                         cwd="/")  # nothing of eegview is importable from here except through the boot frame
    p.stdin.write(boot_frame())
    p.stdin.flush()
    return p


def test_ssh_command_shape():
    cmd = ssh_command("mycluster", "/path/to/venv/bin/python")
    assert cmd[0] == "ssh" and cmd[-2] == "mycluster"
    opts = " ".join(cmd[1:-2])
    for o in ("ControlMaster=no", "BatchMode=yes", "ProxyCommand=/usr/bin/false", "PasswordAuthentication=no",
              "PubkeyAuthentication=no", "KbdInteractiveAuthentication=no", "GSSAPIAuthentication=no",
              "HostbasedAuthentication=no"):
        assert o in opts
    boot = bootstrap()
    assert "'" not in boot and "\n" not in boot and "$" not in boot and "`" not in boot
    remote = shlex.split(cmd[-1])
    assert remote[:3] == ["/path/to/venv/bin/python", "-u", "-c"] and remote[3] == boot
    assert check_command("mycluster") == ["ssh", "-o", "BatchMode=yes", "-O", "check", "mycluster"]


def test_end_to_end_requests():
    b = backend()
    try:
        res, _ = b.request("ping", {})
        assert res["pong"] is True
        lst, _ = b.request("recordings", ENTRY, {"q": "routine"})
        assert [i["id"] for i in lst["items"]] == ["routine_10min"]
        info, _ = b.request("recording", ENTRY, {"rec": "routine_10min"})
        assert info["fs"] == 256.0
        h, body = b.request("tile", ENTRY, {"rec": "routine_10min", "montage": "banana", "level": 1, "index": 2,
                                            "hp": 0.5, "lp": 70, "notch": 60})
        hh, data = tiles.decode(body)
        assert hh == h and data.shape == (h["channels"], 1024, 2)
        mres, payload = b.request("measures", ENTRY, {"rec": "routine_10min", "t0": 100, "t1": 110})
        assert mres["available"] and mres["segments"] == 9 and len(mres["electrodes"]) == 19 and payload == b""
        assert info["measures"] == {"available": True, "why": "", "electrodes": 19}
        with pytest.raises(ServiceError) as e:
            b.request("recording", ENTRY, {"rec": "nope"})
        assert e.value.status == 404
        with pytest.raises(ServiceError) as e:
            b.request("tile", ENTRY, {"rec": "routine_10min", "level": "abc"})
        assert e.value.status == 400
        assert b.spawns == 1
    finally:
        b.close()


def test_out_of_order_replies_and_error_frames():
    p = spawn()
    try:
        slow = {"id": 1, "op": "tile", "dataset": ENTRY,
                "args": {"rec": "overnight_8h", "montage": "raw", "level": 12, "index": 0, "hp": 0.3}}
        p.stdin.write(frames.encode(slow))
        p.stdin.write(frames.encode({"id": 2, "op": "ping", "dataset": {}, "args": {}}))
        p.stdin.write(frames.encode({"id": 3, "op": "bogus", "dataset": {}, "args": {}}))
        p.stdin.flush()
        got = [frames.read(p.stdout) for _ in range(3)]
        ids = [g[0]["id"] for g in got]
        assert ids[-1] == 1 and set(ids) == {1, 2, 3}
        by = {g[0]["id"]: g for g in got}
        assert by[2][0]["ok"] is True and by[3][0] == {"id": 3, "ok": False, "error": "unknown op 'bogus'",
                                                       "status": 400}
        h, data = tiles.decode(by[1][1])
        assert by[1][0]["result"] == h and h["level"] == 12
        p.stdin.close()  # EOF: the worker exits
        assert p.wait(timeout=20) == 0
    finally:
        if p.poll() is None:
            p.kill()


def test_idle_exit():
    p = spawn({"EEGVIEW_IDLE_EXIT_S": "0.3"})
    try:
        t = time.time()
        assert p.wait(timeout=20) == 0
        assert time.time() - t < 15
        assert b"idle" in p.stderr.read()
    finally:
        if p.poll() is None:
            p.kill()


def test_offline_check_blocks_spawn():
    b = backend(check=FAIL)
    for _ in range(3):
        with pytest.raises(Offline) as e:
            b.request("ping", {})
        assert e.value.status == 503 and "ssh connection to mycluster is not open: run `ssh mycluster`" in str(e.value)
    assert b.spawns == 0 and b.checks == 3
    assert b.status()[0] == "offline"


def test_dead_worker_is_not_respawned_in_a_loop():
    b = backend(command=OK, check=OK)
    for k in range(3):
        with pytest.raises(ServiceError) as e:
            b.request("ping", {}, timeout=10)
        assert e.value.status == 503
        assert b.spawns == k + 1 and b.checks == k + 1  # one fresh check and one spawn per request
    time.sleep(0.5)
    assert b.spawns == 3  # nothing respawns in the background


def test_timeout():
    hang = [sys.executable, "-c", "import sys, time; sys.stdin.buffer.read(8); time.sleep(30)"]
    b = backend(command=hang, timeout=0.5)
    try:
        with pytest.raises(ServiceError) as e:
            b.request("ping", {})
        assert e.value.status == 504 and "timed out" in str(e.value)
    finally:
        b.close()


def test_spawn_failure_is_an_error():
    b = backend(command=["/nonexistent/python"])
    with pytest.raises(ServiceError) as e:
        b.request("ping", {})
    assert e.value.status == 503 and b.spawns == 1
