"""Registry parsing and validation (eegview/registry.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eegview import registry  # noqa: E402
from eegview.registry import RegistryError  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "datasets.example.toml"


def write(tmp_path, text: str) -> str:
    p = tmp_path / "datasets.toml"
    p.write_text(text)
    return str(p)


def test_example_parses():
    reg = registry.load(str(EXAMPLE))
    ids = [d["id"] for d in reg.datasets]
    assert ids[-2:] == ["synthetic", "samples"] and "chbmit" in ids and "tuh" in ids
    assert reg.hosts["cluster"]["ssh"] == "mycluster"
    tuh = reg.dataset("tuh")
    assert tuh["host"] == "cluster" and tuh["annotations"] == ["tuh"] and tuh["line_freq"] == 60.0
    assert reg.dataset("sleep-edf")["glob"] == ["*-PSG.edf"]
    assert reg.model("final")["checkpoint"]
    for d in ("tuh", "tusz", "tuar", "tusl", "tuev", "tuab", "tuep"):  # every TUH example is marked restricted
        assert reg.dataset(d)["restricted"] is True


def test_example_has_no_real_paths():
    text = EXAMPLE.read_text()
    for line in text.splitlines():
        if line.strip().startswith(("root", "python", "checkpoint")):
            assert "/path/" in line, line


def test_defaults_and_extras(tmp_path):
    reg = registry.load(write(tmp_path, '[[dataset]]\nid = "a"\nroot = "~/x"\nmontage_hint = 3\n'))
    a = reg.dataset("a")
    assert a["format"] == "edf" and a["name"] == "a" and a["annotations"] == [] and a["montage_hint"] == 3
    assert not a["root"].startswith("~") and a["restricted"] is False and "montage" not in a
    assert reg.path.endswith("datasets.toml")
    reg = registry.load(write(tmp_path, '[[dataset]]\nid = "b"\nroot = "/x"\nrestricted = true\nmontage = "tcp"\n'))
    assert reg.dataset("b")["restricted"] is True and reg.dataset("b")["montage"] == "tcp"


@pytest.mark.parametrize("text,msg", [
    ('[[dataset]]\nid = "a"\nroot = "/x"\nformat = "mat"\n', "unknown format"),
    ('[[dataset]]\nid = "a"\nroot = "/x"\nhost = "h"\n', "not defined"),
    ('[[dataset]]\nid = "a"\nroot = "/x"\nannotations = ["chbmit", "magic"]\n', "unknown annotation"),
    ('[[dataset]]\nid = "a"\nroot = "/x"\n[[dataset]]\nid = "a"\nroot = "/y"\n', "duplicate dataset id"),
    ('[[dataset]]\nid = "synthetic"\nroot = "/x"\n', "reserved"),
    ('[[dataset]]\nid = "a"\n', "`root`"),
    ('[[dataset]]\nid = "a b"\nroot = "/x"\n', "`id`"),
    ('[[dataset]]\nid = "a"\nroot = "/x"\nline_freq = "60"\n', "line_freq"),
    ('[[dataset]]\nid = "a"\nroot = "/x"\nlisting_ttl_days = 0\n', "listing_ttl_days"),
    ('[[dataset]]\nid = "a"\nroot = "/x"\nlisting_timeout_s = "long"\n', "listing_timeout_s"),
    ('[[dataset]]\nid = "a"\nroot = "/x"\nrestricted = "yes"\n', "restricted"),
    ('[[dataset]]\nid = "a"\nroot = "/x"\nmontage = "laplacian"\n', "unknown montage"),
    ('[[host]]\nid = "h"\n', "`ssh`"),
    ('[[host]]\nid = "h"\nssh = "-oProxyCommand=x"\n', "`ssh`"),
    ('[[model]]\nid = "m"\n', "checkpoint"),
    ('[[datasets]]\nid = "a"\n', "unknown table"),
    ('[[dataset]\n', "not valid TOML"),
])
def test_validation_errors(tmp_path, text, msg):
    with pytest.raises(RegistryError, match=msg):
        registry.load(write(tmp_path, text))


def test_search_order(tmp_path, monkeypatch):
    p = write(tmp_path, '[[dataset]]\nid = "env"\nroot = "/x"\n')
    monkeypatch.setenv("EEGVIEW_REGISTRY", p)
    assert registry.load().dataset("env")
    other = tmp_path / "o.toml"
    other.write_text('[[dataset]]\nid = "cli"\nroot = "/x"\n')
    assert registry.load(str(other)).dataset("cli")  # --registry wins
    with pytest.raises(RegistryError, match="does not exist"):
        registry.load(str(tmp_path / "missing.toml"))
    monkeypatch.delenv("EEGVIEW_REGISTRY")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(registry.Path, "home", lambda: tmp_path / "nohome")
    reg = registry.load()
    assert reg.path is None and [d["id"] for d in reg.datasets] == ["synthetic", "samples"]
    (work / "datasets.toml").write_text('[[dataset]]\nid = "cwd"\nroot = "/x"\n')
    assert registry.load().dataset("cwd")  # ./datasets.toml in the current directory
