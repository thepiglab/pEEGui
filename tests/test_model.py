"""Model overlay (eegview/model.py): token grids, channel mapping, conditioning, and run() on tiny
random models of every chunking kind (fixed, learned router, frozen-teacher cuts)."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from eegview import model as vm  # noqa: E402

# The overlay needs the eegfm package (installed, or found through $EEGVIEW_EEGFM_SRC) and PyTorch; without them
# this whole file is skipped (test_http.py covers the replies the server gives then).
vm._ensure_src()
torch = pytest.importorskip("torch")
pytest.importorskip("eegfm")

from eegfm.config import Config  # noqa: E402
from eegfm.data.channels import TCP_20, TEN_TWENTY  # noqa: E402
from eegfm.model.chunking import chunk, fixed_boundaries  # noqa: E402
from eegfm.model.hnet import EEGHNet, ModelConfig  # noqa: E402
from eegfm.model.jepa import JEPA, JEPAConfig  # noqa: E402
from eegfm.train import save_checkpoint  # noqa: E402

SIZE = dict(d_enc=16, d_main=32, main_depth=2, n_heads=2)
REF_NAMES = [f"EEG {n}-REF" for n in TEN_TWENTY] + ["EKG", "Photic"]


def save_run(path: Path, model_kw: dict, window_s: float = 10.0, jepa: JEPAConfig | None = None, seed: int = 0,
             config_json: bool = False) -> str:
    torch.manual_seed(seed)
    cfg = Config()
    cfg.model = ModelConfig(**{**SIZE, **model_kw})
    cfg.jepa = jepa or JEPAConfig(mode="ema")
    cfg.train.window_s = window_s
    cfg.train.montage = "tcp20,avg,ref"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(JEPA(cfg.model, cfg.jepa), cfg, 0, path)
    if config_json:
        (path.parent / "config.json").write_text(cfg.to_json())
    return str(path)


def noise(n_ch: int, seconds: float, sf: float = 256.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sf)) / sf
    x = 20 * rng.standard_normal((n_ch, len(t))) + 30 * np.sin(2 * np.pi * 10 * t) * (t > seconds / 2)
    return x.astype(np.float32)


@pytest.fixture(scope="module")
def fixed_ckpt(tmp_path_factory):
    return save_run(tmp_path_factory.mktemp("fixed") / "ckpt.pt", {"chunking": "fixed", "target_ratio": 16})


@pytest.fixture(scope="module")
def teacher_ckpt(tmp_path_factory):
    return save_run(tmp_path_factory.mktemp("teacher") / "ckpt.pt",
                    {"chunking": "fixed", "target_ratio": 16, "target_depths": 2}, seed=11)


# ---- pure helpers -------------------------------------------------------------------------------------------------
def test_token_grid_ten_seconds():
    e = vm.token_grid(2000, 4, 16, 200.0)
    assert len(e) == 33 and e[0] == 0.0 and e[-1] == 10.0
    assert e[1] == pytest.approx(0.32) and e[-1] - e[-2] == pytest.approx(0.08)


def test_token_grid_drops_partial_frame():
    assert vm.frame_count(2003, 4) == 500
    assert vm.token_grid(2003, 4, 16, 200.0)[-1] == 10.0


@pytest.mark.parametrize("T,stride,every", [(2000, 4, 16), (1000, 4, 8), (2000, 4, 64), (1234, 2, 7)])
def test_token_grid_matches_model_chunks(T, stride, every):
    """The helper equals the model's own fixed chunks on the frames its stem makes."""
    net = EEGHNet(ModelConfig(**SIZE, frame_stride=stride, chunking="fixed", target_ratio=every)).eval()
    with torch.no_grad():
        h = net.encode(torch.randn(1, 2, T), torch.tensor([[1, 2]]))
    ck = chunk(h, *fixed_boundaries(2, h.shape[1], every, h.device))
    got = vm.edges_from_chunks(ck.start[0].numpy(), ck.length[0].numpy(), ck.valid[0].numpy(), stride / 200.0)
    assert got == pytest.approx(vm.token_grid(T, stride, every, 200.0))


def test_edges_from_chunks_ignores_padding():
    e = vm.edges_from_chunks([0, 5, 9, 12, 12], [5, 4, 3, 0, 0], [1, 1, 1, 0, 0], 0.02)
    assert e == pytest.approx([0.0, 0.1, 0.18, 0.24])
    assert vm.edges_from_chunks([4], [0], [False], 0.02) == []


def test_token_change():
    z = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [9.0, 9.0]])
    c = vm.token_change(z, [1, 1, 1, 1, 0])
    assert c == pytest.approx([0.0, 0.0, 1.0, 1.0])
    assert vm.token_change(np.zeros((0, 3))) == []


# ---- channels ----------------------------------------------------------------------------------------------------
def test_map_referential_standard_order():
    names = list(reversed(REF_NAMES)) + ["EEG A1-REF"]
    sel = vm.map_channels(names)
    assert sel["kind"] == "referential" and sel["model_names"] == TEN_TWENTY
    assert [names[i] for i in sel["use"]] == [f"EEG {n}-REF" for n in TEN_TWENTY]
    assert set(sel["skipped"]) == {"EKG", "Photic", "EEG A1-REF"} and 0 not in sel["ids"]


def test_map_modern_names_and_ear_reference():
    modern = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    names = [f"{modern.get(n, n).title()}-A1" for n in TEN_TWENTY]
    sel = vm.map_channels(names)
    assert sel["model_names"] == TEN_TWENTY and not sel["skipped"]


def test_map_bipolar_old_temporal_names():
    names = ["EEG FP1-F7", "EEG F7-T7", "EEG T7-P7", "P7-O1", "FP1-F3", "C3-P3-0", "ECG", "X1-X2"]
    sel = vm.map_channels(names)
    assert sel["kind"] == "bipolar"
    assert sel["model_names"] == ["FP1-F7", "F7-T3", "T3-T5", "T5-O1", "FP1-F3", "C3-P3"]
    assert set(sel["skipped"]) == {"ECG", "X1-X2"}


def test_map_partial_referential():
    sel = vm.map_channels(["Fp1", "Fp2", "Cz", "Oz", "foo"])
    assert sel["kind"] == "referential" and set(sel["model_names"]) == {"FP1", "FP2", "CZ", "OZ"}
    assert "missing" in sel["note"]


# ---- configs and listing -------------------------------------------------------------------------------------------
def test_list_default_is_base_preset():
    from eegfm.config import build_config

    (item,) = vm.list_models([])
    base = build_config("base", [])
    assert item["id"] == "default" and item["weights"] is False
    assert item["window_s"] == base.train.window_s and item["chunking"] == base.model.chunking
    assert item["frame_s"] == pytest.approx(base.model.frame_stride / 200.0)


def test_list_fixed_checkpoint(fixed_ckpt):
    (item,) = vm.list_models([{"id": "f", "name": "Fixed", "checkpoint": fixed_ckpt}])
    assert item["weights"] and item["sfreq"] == 200.0 and item["window_s"] == 10.0
    assert item["token_frames"] == 16 and item["tokens_per_window"] == 32
    assert item["last_token_s"] == pytest.approx(0.08) and item["token_s"] == pytest.approx(0.32)
    assert item["token_edges_s"] == vm.token_grid(2000, 4, 16, 200.0)
    assert item["chunking"] == "fixed" and item["cut_mode"] == ""
    assert "TCP" in item["channels"] and "referential" in item["channels"]
    assert vm.read_plan({"checkpoint": fixed_ckpt}) == {"window_s": 10.0, "pad_s": vm.PAD_S}
    json.dumps(item)


def test_list_prefers_config_json_and_tolerates_unknown_keys(tmp_path):
    cfg = Config()
    cfg.train.window_s, cfg.model.chunking, cfg.model.target_ratio = 4.0, "fixed", 10
    d = json.loads(cfg.to_json())
    d["model"]["some_removed_option"] = 1
    p = tmp_path / "config.json"
    p.write_text(json.dumps(d))
    (item,) = vm.list_models([{"id": "c", "config": str(p)}])
    assert item["weights"] is False and item["tokens_per_window"] == 20 and item["window_s"] == 4.0
    assert "some_removed_option" in item["note"]
    (bad,) = vm.list_models([{"id": "x", "checkpoint": str(tmp_path / "missing.pt")}])
    assert bad["weights"] is False and "not found" in bad["note"]


# ---- conditioning ----------------------------------------------------------------------------------------------------
def test_condition_matches_eegfm():
    from eegfm.eval.tasks import condition as ref

    x = noise(3, 20, 256.0)
    np.testing.assert_allclose(vm.condition(x, 256.0, 60.0, 200.0), ref(x.astype(np.float64), 256.0, 60.0), atol=1e-6)
    assert vm.condition(x, 256.0, 0, 200.0).shape == (3, 4000)


# ---- run ------------------------------------------------------------------------------------------------------------
def test_run_fixed(fixed_ckpt):
    entry = {"id": "f", "checkpoint": fixed_ckpt, "device": "cpu"}
    r = vm.run(entry, noise(len(REF_NAMES), 22), 256.0, REF_NAMES, 6.0, 60.0)
    grid = vm.list_models([entry])[0]["token_edges_s"]
    assert r["cuts"] == "fixed" and r["shared_across_channels"] and r["window_s"] == 10.0
    assert [row["channel"] for row in r["rows"]] == REF_NAMES[:19] and r["skipped"] == ["EKG", "Photic"]
    for row in r["rows"]:
        assert row["edges_s"] == grid and row["p"] is None
        assert len(row["change"]) == 32 and row["change"][0] == 0.0
    assert r["change_all"]["edges_s"] == grid and len(r["change_all"]["change"]) == 32
    assert r["note"] == "" and r["elapsed_ms"] >= 0
    json.dumps(r)


def test_run_short_tail_is_padded(fixed_ckpt):
    entry = {"id": "f", "checkpoint": fixed_ckpt, "device": "cpu"}
    r = vm.run(entry, noise(19, 8), 256.0, REF_NAMES[:19], 0.0, 50.0)
    assert "zeros" in r["note"] and r["rows"][0]["edges_s"][-1] == 10.0


def test_run_bipolar_200hz(fixed_ckpt):
    names = [f"{a}-{b}" for a, b in TCP_20]
    r = vm.run({"id": "f", "checkpoint": fixed_ckpt, "device": "cpu"}, noise(len(names), 20, 200.0), 200.0, names,
               5.0, 0)
    assert len(r["rows"]) == 20 and r["skipped"] == []


def test_run_errors(fixed_ckpt, tmp_path):
    with pytest.raises(ValueError, match="no weights"):
        vm.run({"id": "c"}, noise(19, 20), 256.0, REF_NAMES[:19], 5.0, 60.0)
    with pytest.raises(ValueError, match="fewer than 2"):
        vm.run({"id": "f", "checkpoint": fixed_ckpt}, noise(2, 20), 256.0, ["EKG", "Cz"], 5.0, 60.0)


def test_run_dynamic_router(tmp_path):
    ck = save_run(tmp_path / "dyn" / "ckpt.pt", {"chunking": "dynamic", "target_ratio": 8},
                  window_s=5.0, jepa=JEPAConfig(mode="lejepa"), config_json=True)
    (item,) = vm.list_models([{"id": "d", "checkpoint": ck}])
    assert item["token_edges_s"] is None and item["chunking"] == "dynamic" and item["window_s"] == 5.0
    r = vm.run({"id": "d", "checkpoint": ck, "device": "cpu"}, noise(19, 17), 256.0, REF_NAMES[:19], 6.0, 60.0)
    assert r["cuts"] == "learned"
    for row in r["rows"]:
        e = row["edges_s"]
        assert e[0] == 0.0 and e[-1] == pytest.approx(5.0) and all(b > a for a, b in zip(e, e[1:]))
        assert len(row["change"]) == len(e) - 1 and len(row["p"]) == 250
        assert all(0.0 <= v <= 1.0 for v in row["p"])
    if not r["shared_across_channels"]:
        assert r["change_all"] is None


def test_run_cut_uniform(tmp_path, teacher_ckpt):
    jc = JEPAConfig(mode="ema", frozen_teacher_ckpt=teacher_ckpt)
    ck = save_run(tmp_path / "uni" / "ckpt.pt", {"chunking": "fixed", "target_ratio": 64, "pred_depth": 1,
                                                 "target_depths": 2, "cut_mode": "uniform"}, jepa=jc)
    (item,) = vm.list_models([{"id": "u", "checkpoint": ck}])
    assert item["cut_mode"] == "uniform" and item["token_frames"] == 64 and item["tokens_per_window"] == 8
    assert item["token_edges_s"] == vm.token_grid(2000, 4, 64, 200.0) and item["last_token_s"] == pytest.approx(1.04)
    r = vm.run({"id": "u", "checkpoint": ck, "device": "cpu"}, noise(19, 22), 256.0, REF_NAMES[:19], 6.0, 60.0)
    assert r["cuts"] == "uniform" and r["shared_across_channels"] and "16-frame" in r["note"]
    assert r["rows"][0]["edges_s"] == item["token_edges_s"]


def test_run_cut_teacher(tmp_path, teacher_ckpt):
    jc = JEPAConfig(mode="ema", frozen_teacher_ckpt=teacher_ckpt)
    ck = save_run(tmp_path / "tea" / "ckpt.pt", {"chunking": "fixed", "target_ratio": 64, "pred_depth": 1,
                                                 "target_depths": 2, "cut_mode": "teacher"}, jepa=jc)
    (item,) = vm.list_models([{"id": "t", "checkpoint": ck}])
    assert item["token_edges_s"] is None and item["tokens_per_window"] == 8
    entry = {"id": "t", "checkpoint": ck, "device": "cpu"}
    names = REF_NAMES[:19]
    seen = set()
    for seed in (0, 1, 2):
        r = vm.run(entry, noise(19, 22, seed=seed), 256.0, names, 6.0, 60.0)
        assert r["cuts"] == "teacher" and r["shared_across_channels"]
        e = np.array(r["rows"][0]["edges_s"])
        assert len(e) == 9 and e[0] == 0 and e[-1] == pytest.approx(10.0)
        cells = np.round(e[:-1] / 0.32, 6)  # cuts lie on the teacher's 16-frame cells: 2 to 8 cells long
        assert np.allclose(cells, np.round(cells)) and np.all(np.diff(np.round(cells)) >= 2)
        seen.add(tuple(e))
    # the teacher's path in the config missing: an explicit `teacher` on the entry is needed
    moved = tmp_path / "moved_teacher.pt"
    os.replace(teacher_ckpt, moved)
    try:
        vm._model_cache.clear()
        with pytest.raises(ValueError, match="teacher = "):
            vm.run(entry, noise(19, 22), 256.0, names, 6.0, 60.0)
        r = vm.run({**entry, "teacher": str(moved)}, noise(19, 22), 256.0, names, 6.0, 60.0)
        assert r["cuts"] == "teacher"
    finally:
        os.replace(moved, teacher_ckpt)


def test_run_cut_teacher_rejects_other_weights(tmp_path, teacher_ckpt):
    jc = JEPAConfig(mode="ema", frozen_teacher_ckpt=teacher_ckpt)
    ck = save_run(tmp_path / "rot" / "ckpt.pt", {"chunking": "fixed", "target_ratio": 64, "pred_depth": 1,
                                                 "target_depths": 2, "cut_mode": "rotated"}, jepa=jc)
    other = save_run(tmp_path / "other" / "ckpt.pt", {"chunking": "fixed", "target_ratio": 16, "target_depths": 2},
                     seed=99)
    r = vm.run({"id": "r", "checkpoint": ck, "device": "cpu"}, noise(19, 22), 256.0, REF_NAMES[:19], 6.0, 60.0)
    assert r["cuts"] == "rotated" and len(r["rows"][0]["edges_s"]) == 9
    with pytest.raises(RuntimeError, match="other weights"):
        vm.run({"id": "r", "checkpoint": ck, "teacher": other, "device": "cpu"}, noise(19, 22), 256.0,
               REF_NAMES[:19], 6.0, 60.0)


def test_model_cache_bounded(tmp_path, fixed_ckpt):
    vm._model_cache.clear()
    paths = [fixed_ckpt] + [save_run(tmp_path / f"m{i}" / "ckpt.pt", {"chunking": "fixed", "target_ratio": 16})
                            for i in range(2)]
    for p in paths:
        vm.run({"id": "m", "checkpoint": p, "device": "cpu"}, noise(19, 22), 256.0, REF_NAMES[:19], 6.0, 60.0)
    assert len(vm._model_cache) <= vm.MAX_MODELS


# ---- a real checkpoint (path from EEGVIEW_TEST_CKPT; skipped without it) --------------------------------------------
@pytest.mark.skipif(not os.path.isfile(os.environ.get("EEGVIEW_TEST_CKPT", "")), reason="EEGVIEW_TEST_CKPT not set")
def test_real_checkpoint():
    entry = {"id": "real", "checkpoint": os.environ["EEGVIEW_TEST_CKPT"], "device": "cpu"}
    (item,) = vm.list_models([entry])
    w = item["window_s"]
    r = vm.run(entry, noise(len(REF_NAMES), w + 12), 256.0, REF_NAMES, 6.0, 60.0)
    if item["token_edges_s"] is not None:
        assert r["shared_across_channels"] and r["rows"][0]["edges_s"] == item["token_edges_s"]
    for row in r["rows"]:
        assert row["edges_s"][0] == 0.0 and row["edges_s"][-1] == pytest.approx(w)
