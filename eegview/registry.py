"""Dataset registry (local side, Python 3.11+ for tomllib).

Search order: --registry, $EEGVIEW_REGISTRY, ./datasets.toml (the current directory), ~/.config/eegview/datasets.toml.
Tables: [[host]] (id, ssh = ssh config host alias, python), [[dataset]] (id, name, host, root, format, glob, exclude,
annotations, line_freq, montage (the one a recording opens in), restricted (keep nothing from it on this machine's
disk), plus free extras passed through to the service), [[model]] (id, name, checkpoint and/or
config, passed untouched to eegview.model). The built-in `synthetic` dataset is always present.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .annotations import NAMES as ANNOTATION_NAMES
from .montage import MONTAGES
from .sources import FORMATS
from .synthetic import ENTRY as SYNTHETIC_ENTRY

# Short public recordings shipped with the package (samples/SOURCES.md): EDF+ files with their annotations inside.
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
SAMPLES_ENTRY = {"id": "samples", "name": "PhysioNet samples", "format": "edf", "annotations": [],
                 "root": str(SAMPLES_DIR),
                 # mains frequency of each sample's recording site (the notch the model's conditioning uses)
                 "line_freq_by_rec": {"chbmit-chb01_03.edf": 60.0, "eegmmidb-S001R04.edf": 60.0,
                                      "siena-PN00-1.edf": 50.0, "hmc-SN001.edf": 50.0, "nmt-0000137.edf": 50.0,
                                      "adftd-sub-001.edf": 50.0, "adftd-sub-060.edf": 50.0}}

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class RegistryError(ValueError):
    pass


@dataclass
class Registry:
    path: str | None = None
    hosts: dict = field(default_factory=dict)
    datasets: list = field(default_factory=list)
    models: list = field(default_factory=list)

    def dataset(self, ds_id: str) -> dict | None:
        return next((d for d in self.datasets if d["id"] == ds_id), None)

    def model(self, mid: str) -> dict | None:
        return next((m for m in self.models if m["id"] == mid), None)


def candidates(cli_path: str | None = None) -> list:
    out = []
    if cli_path:
        out.append(("--registry", Path(cli_path).expanduser()))
    env = os.environ.get("EEGVIEW_REGISTRY")
    if env:
        out.append(("$EEGVIEW_REGISTRY", Path(env).expanduser()))
    out.append(("cwd", Path.cwd() / "datasets.toml"))
    out.append(("user", Path.home() / ".config" / "eegview" / "datasets.toml"))
    return out


def find(cli_path: str | None = None) -> Path | None:
    for origin, p in candidates(cli_path):
        if p.is_file():
            return p
        if origin in ("--registry", "$EEGVIEW_REGISTRY"):
            raise RegistryError(f"registry {p} (from {origin}) does not exist")
    return None


def load(cli_path: str | None = None) -> Registry:
    p = find(cli_path)
    if p is None:
        return parse({}, None)
    try:
        data = tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise RegistryError(f"{p}: not valid TOML: {e}")
    return parse(data, str(p))


def _str_list(v, what: str) -> list:
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, list) and all(isinstance(x, str) for x in v):
        return list(v)
    raise RegistryError(f"{what} must be a string or a list of strings")


def parse(data: dict, path: str | None) -> Registry:
    where = path or "<registry>"
    unknown = set(data) - {"host", "dataset", "model"}
    if unknown:
        raise RegistryError(f"{where}: unknown table(s) {sorted(unknown)}; use [[host]], [[dataset]], [[model]]")
    reg = Registry(path=path)
    for i, h in enumerate(data.get("host", []) or []):
        what = f"{where}: host[{i}]"
        if not isinstance(h, dict):
            raise RegistryError(f"{what} must be a table")
        hid = h.get("id")
        if not isinstance(hid, str) or not _ID.match(hid):
            raise RegistryError(f"{what}: `id` must be a name of letters, digits, '_', '.', '-'")
        if hid in reg.hosts:
            raise RegistryError(f"{what}: duplicate host id {hid!r}")
        ssh = h.get("ssh")
        if not isinstance(ssh, str) or not ssh.strip() or ssh.startswith("-") or any(c.isspace() for c in ssh):
            raise RegistryError(f"{what} ({hid}): `ssh` must be an ssh config host alias (no spaces)")
        py = h.get("python", "python3")
        if not isinstance(py, str) or not py.strip():
            raise RegistryError(f"{what} ({hid}): `python` must be the interpreter path on that machine")
        reg.hosts[hid] = {**h, "id": hid, "ssh": ssh, "python": py}
    ids = set()
    for i, d in enumerate(data.get("dataset", []) or []):
        what = f"{where}: dataset[{i}]"
        if not isinstance(d, dict):
            raise RegistryError(f"{what} must be a table")
        did = d.get("id")
        if not isinstance(did, str) or not _ID.match(did):
            raise RegistryError(f"{what}: `id` must be a name of letters, digits, '_', '.', '-'")
        what = f"{what} ({did})"
        if did in ids or did == SYNTHETIC_ENTRY["id"]:
            raise RegistryError(f"{what}: duplicate dataset id {did!r}" + (" (reserved for the built-in)"
                                                                          if did == "synthetic" else ""))
        ids.add(did)
        fmt = d.get("format", "edf")
        if fmt not in FORMATS:
            raise RegistryError(f"{what}: unknown format {fmt!r} (choose from {', '.join(FORMATS)})")
        host = d.get("host")
        if host is not None and host not in reg.hosts:
            raise RegistryError(f"{what}: host {host!r} is not defined in a [[host]] table")
        root = d.get("root")
        if fmt != "synthetic" and (not isinstance(root, str) or not root.strip()):
            raise RegistryError(f"{what}: `root` (the dataset folder, or the .zip for zip-edf) is required")
        if isinstance(root, str) and host is None:
            root = str(Path(root).expanduser())
        ann = _str_list(d.get("annotations"), f"{what}: `annotations`")
        bad = [a for a in ann if a not in ANNOTATION_NAMES]
        if bad:
            raise RegistryError(f"{what}: unknown annotation source(s) {bad} (choose from "
                                f"{', '.join(ANNOTATION_NAMES)})")
        lf = d.get("line_freq")
        if lf is not None and (not isinstance(lf, (int, float)) or isinstance(lf, bool) or lf <= 0):
            raise RegistryError(f"{what}: `line_freq` must be a positive number (50 or 60)")
        restricted = d.get("restricted", False)
        if not isinstance(restricted, bool):
            raise RegistryError(f"{what}: `restricted` must be true or false")
        mont = d.get("montage")
        if mont is not None and mont not in MONTAGES:
            raise RegistryError(f"{what}: unknown montage {mont!r} (choose from {', '.join(MONTAGES)})")
        for k in ("listing_ttl_days", "listing_timeout_s"):
            v = d.get(k)
            if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0):
                raise RegistryError(f"{what}: `{k}` must be a positive number")
        entry = dict(d)
        entry.update({"id": did, "name": str(d.get("name", did)), "format": fmt, "annotations": ann,
                      "restricted": restricted})
        if root is not None:
            entry["root"] = root
        if "glob" in d:
            entry["glob"] = _str_list(d["glob"], f"{what}: `glob`")
        if "exclude" in d:
            entry["exclude"] = _str_list(d["exclude"], f"{what}: `exclude`")
        if lf is not None:
            entry["line_freq"] = float(lf)
        reg.datasets.append(entry)
    reg.datasets.append(dict(SYNTHETIC_ENTRY))
    if SAMPLES_DIR.is_dir() and not any(d["id"] == SAMPLES_ENTRY["id"] for d in reg.datasets):
        reg.datasets.append(dict(SAMPLES_ENTRY))
    mids = set()
    for i, m in enumerate(data.get("model", []) or []):
        what = f"{where}: model[{i}]"
        if not isinstance(m, dict):
            raise RegistryError(f"{what} must be a table")
        mid = m.get("id")
        if not isinstance(mid, str) or not _ID.match(mid):
            raise RegistryError(f"{what}: `id` must be a name of letters, digits, '_', '.', '-'")
        if mid in mids:
            raise RegistryError(f"{what}: duplicate model id {mid!r}")
        mids.add(mid)
        if not m.get("checkpoint") and not m.get("config"):
            raise RegistryError(f"{what} ({mid}): give `checkpoint` and/or `config`")
        reg.models.append({**m, "id": mid, "name": str(m.get("name", mid))})
    return reg
