"""Model overlay: how one of the lab's EEG foundation models (eegfm.model.hnet.EEGHNet) splits a window into tokens.

Optional. It needs the lab's `eegfm` package and PyTorch: an installed `eegfm`, or a directory containing `eegfm/`
named by $EEGVIEW_EEGFM_SRC. Without them available() says so and the server lists no models.

Entry points, used by the HTTP server (see API.md, `/api/models` and `/api/model/run`):

    available()           (True, "") when eegfm and torch can be imported, else (False, one sentence why not)
    list_models(entries)  the registry's [[model]] tables -> the JSON objects of /api/models
    read_plan(entry)      {"window_s", "pad_s"}: how much signal run() wants around a window
    run(entry, raw, ...)  one forward pass on one window -> the JSON object of /api/model/run

Everything about the token grid comes from the run's own config (a checkpoint's "config", or a run's config.json).
The model's frames are non-overlapping groups of `frame_stride` samples (EEGHNet.stem, EEGHNet.encode: the frame
count of a window of T samples is T // frame_stride, trailing samples dropped); a fixed-chunking model groups them
into tokens of `target_ratio` frames from frame 0 (chunking.fixed_boundaries), so the last token of a channel is
short when the frame count is not a multiple. token_grid() computes the same edges.

The pure helpers (token_grid, edges_from_chunks, token_change) need only numpy. Torch, mne, scipy and the eegfm
package are imported lazily inside the functions that need them.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

PAD_S = 6.0  # signal wanted on each side of a window, so the 0.3 Hz high-pass (an ~11 s FIR) settles before it
MAX_MODELS = 2  # loaded models kept in memory
BAND = (0.3, 75.0)  # the band-pass of the pretraining store (eegfm.data.edf.PreprocessConfig)
UNIT_UV, CLIP = 100.0, 20.0  # model input = microvolts / UNIT_UV, clipped to +-CLIP
EAR_REFS = ("A1", "A2", "M1", "M2")

_lock = threading.RLock()
_config_cache: dict[tuple, dict] = {}
_model_cache: OrderedDict[tuple, tuple] = OrderedDict()


# ---- the eegfm package ---------------------------------------------------------------------------------------------
def _findable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _ensure_src() -> None:
    """Make `eegfm` importable: the installed package, else the directory named by $EEGVIEW_EEGFM_SRC when it
    contains `eegfm/`."""
    if _findable("eegfm"):
        return
    src = os.environ.get("EEGVIEW_EEGFM_SRC")
    if src:
        p = Path(src).expanduser().resolve()
        if (p / "eegfm").is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def available() -> tuple[bool, str]:
    """(True, "") when the overlay can work (eegfm and torch importable), else (False, one sentence saying why)."""
    _ensure_src()
    missing = [n for n in ("eegfm", "torch") if not _findable(n)]
    if not missing:
        return True, ""
    return False, (f"The model overlay is unavailable: it needs the eegfm package and PyTorch, and "
                   f"{' and '.join(missing)} cannot be imported (install them, or set $EEGVIEW_EEGFM_SRC to a "
                   "directory that contains eegfm/).")


def model_sfreq() -> float:
    """The model's input rate: the sampling rate of the pretraining store (PreprocessConfig.sfreq)."""
    _ensure_src()
    from eegfm.data.edf import PreprocessConfig

    return float(PreprocessConfig.sfreq)


# ---- pure helpers (numpy only) -----------------------------------------------------------------------------------
def frame_count(n_samples: int, frame_stride: int) -> int:
    """Frames the stem makes of n_samples (EEGHNet.encode: non-overlapping frames, the remainder dropped)."""
    return int(n_samples) // int(frame_stride)


def token_grid(n_samples: int, frame_stride: int, token_frames: int, sfreq: float) -> list[float]:
    """Token edges in seconds of a fixed-chunking model for a window of n_samples: a token starts every
    token_frames frames from frame 0 (chunking.fixed_boundaries) and the last one ends at the last frame."""
    tf = frame_count(n_samples, frame_stride)
    frame_s = frame_stride / sfreq
    starts = np.arange(0, tf, int(token_frames))
    return [float(round(v, 9)) for v in np.r_[starts, tf] * frame_s]


def edges_from_chunks(start, length, valid, frame_s: float) -> list[float]:
    """One row's chunks (start frame, length in frames, valid flag) -> edges in seconds [first start, ..., end]."""
    start, length, valid = (np.asarray(a).reshape(-1) for a in (start, length, valid))
    keep = valid.astype(bool)
    s, n = start[keep].astype(np.int64), length[keep].astype(np.int64)
    if not len(s):
        return []
    order = np.argsort(s, kind="stable")
    s, n = s[order], n[order]
    return [float(round(v, 9)) for v in np.r_[s, s[-1] + n[-1]] * frame_s]


def token_change(tokens, valid=None) -> list[float]:
    """1 - cos(z_i, z_{i-1}) between consecutive valid tokens [S, D] of one row (0 for the first)."""
    z = np.asarray(tokens, dtype=np.float64)
    if valid is not None:
        z = z[np.asarray(valid).astype(bool).reshape(-1)]
    if not len(z):
        return []
    n = np.linalg.norm(z, axis=1)
    zn = z / np.where(n > 0, n, 1.0)[:, None]
    cos = (zn[1:] * zn[:-1]).sum(1)
    return [0.0] + [float(round(1.0 - c, 6)) for c in cos]


def _normalize(raw: str) -> str:
    """A recorded label -> the vocabulary's spelling: each side of a bipolar label normalised on its own (old
    temporal names, so F7-T7 -> F7-T3), a referential label to its electrode (EEG FP1-REF -> FP1), and a channel
    referred to an ear or mastoid (T3-A1) to its electrode unless the pair is itself a vocabulary derivation."""
    _ensure_src()
    from eegfm.data.channels import CHANNEL_INDEX, normalize_name

    name = raw.replace(".", "").strip()
    base = re.sub(r"-\d+$", "", name) if name.count("-") >= 2 else name  # duplicate suffixes like 'T8-P8-0'
    one = normalize_name(base)
    if "-" not in one:
        return one
    parts = [normalize_name(p) for p in re.sub(r"^(EEG|EOG|ECG|EMG)\s+", "", base, flags=re.I).split("-")]
    if len(parts) != 2 or not all(parts):
        return one
    pair = "-".join(parts)
    if pair in CHANNEL_INDEX:
        return pair
    if parts[1] in EAR_REFS and parts[0] in CHANNEL_INDEX:
        return parts[0]
    return pair


def map_channels(names: list[str]) -> dict:
    """Which recorded channels the model reads, in what order.

    Returns {"use": [indices into names], "model_names": [...], "ids": [...], "skipped": [names], "kind":
    "referential" | "bipolar", "note": str}. A referential recording with the 19 10-20 electrodes gives
    those in eegfm's standard 10-20 order (channels.TEN_TWENTY); otherwise every known referential channel in
    vocabulary order. A bipolar one gives its recognised derivations in vocabulary order (the TCP chain). A
    recording with both feeds the larger set. The first recorded channel of a name wins."""
    _ensure_src()
    from eegfm.data.channels import CHANNEL_INDEX, TEN_TWENTY

    ref, bip, first = {}, {}, {}
    for i, raw in enumerate(names):
        n = _normalize(raw)
        if CHANNEL_INDEX.get(n, 0) == 0 or n in first:
            continue
        first[n] = i
        (bip if "-" in n else ref)[n] = i
    note = ""
    if bip and len(bip) >= len(ref):
        kind, chosen = "bipolar", sorted(bip, key=CHANNEL_INDEX.get)
        if ref:
            note = f"bipolar channels used; {len(ref)} referential channel(s) left out"
    elif all(e in ref for e in TEN_TWENTY):
        kind, chosen = "referential", list(TEN_TWENTY)
        extra = len(ref) - len(TEN_TWENTY)
        if extra:
            note = f"the 19 10-20 electrodes used; {extra} other known electrode(s) left out"
    else:
        kind, chosen = "referential", sorted(ref, key=CHANNEL_INDEX.get)
        missing = [e for e in TEN_TWENTY if e not in ref]
        if chosen:
            note = f"not a full 10-20 set (missing {', '.join(missing)}); the known electrodes used"
    if bip and kind == "referential":
        note = (note + "; " if note else "") + f"{len(bip)} bipolar channel(s) left out"
    use = [first[n] for n in chosen]
    used = set(use)
    return {"use": use, "model_names": chosen, "ids": [CHANNEL_INDEX[n] for n in chosen],
            "skipped": [n for i, n in enumerate(names) if i not in used], "kind": kind, "note": note}


# ---- configs -------------------------------------------------------------------------------------------------------
def _mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return -1.0


def _expand(p) -> str:
    return os.path.abspath(os.path.expanduser(str(p))) if p else ""


def _raw_config(entry: dict) -> tuple[dict, str]:
    """The run's config as a dict and where it came from: the entry's `config`, else a config.json beside the
    checkpoint, else the checkpoint's own "config" (one torch.load, cached by path and mtime). No entry with
    either gives eegfm's base preset."""
    cfg_path, ckpt = _expand(entry.get("config")), _expand(entry.get("checkpoint"))
    if not cfg_path and ckpt and os.path.exists(os.path.join(os.path.dirname(ckpt), "config.json")):
        cfg_path = os.path.join(os.path.dirname(ckpt), "config.json")
    src = cfg_path or ckpt
    if not src:
        _ensure_src()
        from dataclasses import asdict

        from eegfm.config import build_config

        return asdict(build_config("base", [])), "base preset"
    key = (src, _mtime(src))
    with _lock:
        if key in _config_cache:
            return _config_cache[key], src
    if key[1] < 0:
        raise ValueError(f"file not found: {src}")
    if cfg_path:
        with open(cfg_path) as f:
            raw = json.load(f)
    else:
        _ensure_src()
        import torch

        try:  # mmap: only the pickled config is read, not the weights
            raw = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)["config"]
        except RuntimeError:  # a file in the legacy (non-zip) format cannot be memory-mapped
            raw = torch.load(ckpt, map_location="cpu", weights_only=False)["config"]
    with _lock:
        _config_cache[key] = raw
    return raw, src


def _config(raw: dict):
    """Config from a dict, dropping keys this version of the code no longer has (listed in the second value)."""
    _ensure_src()
    import dataclasses

    from eegfm.config import Config

    base = Config()
    sections = {f.name: type(getattr(base, f.name)) for f in dataclasses.fields(Config)}
    clean, dropped = {}, []
    for sec, cls in sections.items():
        known = {f.name for f in dataclasses.fields(cls)}
        vals = raw.get(sec, {}) or {}
        clean[sec] = {k: v for k, v in vals.items() if k in known}
        dropped += [f"{sec}.{k}" for k in vals if k not in known]
    return Config.from_dict(clean), dropped


def _channels_text(montage: str) -> str:
    _ensure_src()
    from eegfm.data.channels import MONTAGES

    words = []
    for m in [m.strip() for m in (montage or "").split(",") if m.strip()]:
        if m in MONTAGES:
            w = "bipolar double banana" if m.startswith("banana") else f"bipolar TCP ({m})"
        elif m == "avg":
            w = "average reference"
        elif m == "ref":
            w = "referential 10-20"
        else:
            w = m
        if w not in words:
            words.append(w)
    return ", ".join(words) if words else "as stored in its training data"


def grid_info(cfg) -> dict:
    """The token grid of a config, as /api/models reports it."""
    _ensure_src()
    from eegfm.model.cuts import FRAMES_PER_TOKEN

    m = cfg.model
    sf = model_sfreq()
    n = int(round(cfg.train.window_s * sf))
    tf = frame_count(n, m.frame_stride)
    frame_s = m.frame_stride / sf
    cut = m.cut_mode or ""
    fixed = m.chunking == "fixed" and m.spatial == "channel"
    token_frames = FRAMES_PER_TOKEN if cut else int(m.target_ratio) if fixed else float(m.target_ratio)
    note = []
    edges = None
    if fixed and cut in ("", "uniform"):
        edges = token_grid(n, m.frame_stride, int(token_frames), sf)
        tokens, last = len(edges) - 1, round(edges[-1] - edges[-2], 9)
    else:
        tokens, last = math.ceil(tf / token_frames), None
        if cut:
            note.append(f"cuts placed per window by the frozen teacher ({cut}): {tokens} chunks per channel, "
                        f"2 to 8 cells of 16 frames each, shared across channels")
        else:
            note.append(f"learned boundaries: about {tokens} tokens per channel ({token_frames:g} frames each on "
                        "average), different for every channel and window")
    if cut:
        note.append("the predictor and decoder run on a 16-frame grid; the cuts shown are what the context encoder "
                    "reads")
    if m.spatial != "channel":
        note.append(f"spatial={m.spatial}: tokens are channel groups (not shown by the viewer)")
    return {"sfreq": sf, "window_s": float(cfg.train.window_s), "frame_s": frame_s,
            "token_frames": token_frames, "token_s": round(token_frames * frame_s, 9),
            "tokens_per_window": tokens, "last_token_s": last, "token_edges_s": edges,
            "chunking": m.chunking, "cut_mode": cut, "channels": _channels_text(cfg.train.montage),
            "note": "; ".join(note)}


def list_models(entries: list[dict]) -> list[dict]:
    """The registry's model entries (or the built-in `default`) as /api/models objects."""
    if not entries:
        entries = [{"id": "default", "name": "eegfm base preset (no weights)"}]
    out = []
    for e in entries:
        ckpt = _expand(e.get("checkpoint"))
        item = {"id": e.get("id"), "name": e.get("name") or e.get("id"),
                "weights": bool(ckpt) and os.path.isfile(ckpt)}
        try:
            raw, _ = _raw_config(e)
            cfg, dropped = _config(raw)
            item.update(grid_info(cfg))
            if ckpt and not item["weights"]:
                item["note"] = "; ".join(filter(None, [item["note"], f"checkpoint not found: {ckpt}"]))
            if dropped:
                item["note"] = "; ".join(filter(None, [item["note"], "config keys unknown to this code: "
                                                       + ", ".join(dropped)]))
        except Exception as ex:  # one unreadable entry must not hide the others
            item.update({k: None for k in ("sfreq", "window_s", "frame_s", "token_frames", "token_s",
                                            "tokens_per_window", "last_token_s", "token_edges_s", "chunking",
                                            "cut_mode", "channels")})
            item["weights"] = False
            item["note"] = f"cannot read the config: {ex}"
        out.append(item)
    return out


def read_plan(entry: dict) -> dict:
    raw, _ = _raw_config(entry)
    cfg, _ = _config(raw)
    return {"window_s": float(cfg.train.window_s), "pad_s": PAD_S}


# ---- loading -------------------------------------------------------------------------------------------------------
def _device(entry: dict) -> str:
    want = (entry.get("device") or "auto").lower()
    if want == "auto":
        import torch

        return "mps" if torch.backends.mps.is_available() else "cpu"
    return want


def load_model(entry: dict, device: str = "cpu"):
    """(net, cfg) of the entry's checkpoint, as eval.run.load_encoder builds it, with one addition: the entry's
    `teacher` path, when given, is the frozen teacher of a cut_mode teacher / rotated model (in place of the path in
    its config, which is where it was trained); the stored fingerprint still rejects a file with other weights."""
    _ensure_src()
    import torch
    from eegfm.config import Config
    from eegfm.model.hnet import EEGHNet
    from eegfm.utils import AMP_DTYPES

    ckpt = _expand(entry.get("checkpoint"))
    if not ckpt or not os.path.isfile(ckpt):
        raise ValueError(f"model {entry.get('id')!r} has no weights" + (f" ({ckpt} not found)" if ckpt else
                                                                         ": set checkpoint = \"...\" on its entry"))
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    try:
        cfg = Config.from_dict(state["config"])
    except TypeError as ex:
        raise ValueError(f"the checkpoint's config does not fit this code: {ex}") from ex
    mcfg = cfg.model
    if "router_channel_emb" not in state["config"]["model"]:
        mcfg.router_channel_emb = True  # as load_encoder: checkpoints from before the option used it
    if cfg.jepa.mode in ("ema", "flow"):
        mcfg.proj_dim = 0
    mcfg.grad_ckpt = "none"  # inference only
    fe = state.get("encoder", {}).get("change_fe_cfg")
    net = EEGHNet(mcfg, change_cfg=None if fe is None else json.loads(bytes(fe.tolist()).decode()))
    net.load_state_dict(state["encoder"])
    if mcfg.cut_mode in ("teacher", "rotated"):
        from eegfm.model.jepa import attach_cut_teacher

        teacher = _expand(entry.get("teacher")) or cfg.jepa.frozen_teacher_ckpt
        if not entry.get("teacher") and not (teacher and os.path.isfile(teacher)):
            raise ValueError(f"model {entry.get('id')!r} (cut_mode={mcfg.cut_mode}) needs its frozen teacher, "
                             f"which its config names as {teacher!r} (not on this machine): set "
                             "teacher = \"/path/to/teacher/ckpt.pt\" on the model entry")
        if not os.path.isfile(teacher):
            raise ValueError(f"model {entry.get('id')!r}: teacher file not found: {teacher}")
        attach_cut_teacher(net, teacher, state["encoder"].get("cut_teacher_sha"))
        net.cut_amp = AMP_DTYPES[cfg.train.amp]
    del state
    return net.to(device).eval(), cfg


def _cached_model(entry: dict, device: str):
    ckpt, teacher = _expand(entry.get("checkpoint")), _expand(entry.get("teacher"))
    key = (ckpt, _mtime(ckpt), teacher, _mtime(teacher) if teacher else 0.0, device)
    with _lock:
        if key in _model_cache:
            _model_cache.move_to_end(key)
            return _model_cache[key]
    got = load_model(entry, device)
    with _lock:
        _model_cache[key] = got
        while len(_model_cache) > MAX_MODELS:
            _model_cache.popitem(last=False)
    return got


def _drop_cached(entry: dict, device: str) -> None:
    ckpt = _expand(entry.get("checkpoint"))
    with _lock:
        for k in [k for k in _model_cache if k[0] == ckpt and k[-1] == device]:
            del _model_cache[k]


# ---- conditioning ----------------------------------------------------------------------------------------------------
def condition(x_uv: np.ndarray, sf: float, line_freq: float, out_sf: float) -> np.ndarray:
    """[C, n] microvolts at sf -> float32 [C, n'] at out_sf in units of 100 uV, clipped to +-20: the same steps as
    eegfm.eval.tasks.condition (mains notch and harmonics, 0.3-75 Hz band-pass, polyphase resampling), with
    line_freq <= 0 meaning no notch."""
    from fractions import Fraction

    import mne
    from scipy.signal import resample_poly

    x = np.asarray(x_uv, dtype=np.float64)
    if line_freq and line_freq > 0:
        harmonics = np.arange(line_freq, sf / 2 - 1, line_freq)
        if len(harmonics):
            x = mne.filter.notch_filter(x, sf, harmonics, verbose="ERROR")
    x = mne.filter.filter_data(x, sf, BAND[0], BAND[1] if BAND[1] < sf / 2 - 1 else None, verbose="ERROR")
    if abs(sf - out_sf) > 1e-6:
        frac = Fraction(out_sf / sf).limit_denominator(1000)
        x = resample_poly(x, frac.numerator, frac.denominator, axis=1)
    return np.clip(x / UNIT_UV, -CLIP, CLIP).astype(np.float32)


# ---- run -------------------------------------------------------------------------------------------------------------
def _forward(net, x: np.ndarray, ids: list[int], device: str):
    import torch

    with torch.no_grad():
        xt = torch.from_numpy(x[None]).to(device)
        ch = torch.tensor([ids], dtype=torch.long, device=device)
        out = net.embed(xt, ch)
        ck = out["chunks"]
        return {"z": out["tokens"].float().cpu().numpy(), "start": ck.start.cpu().numpy(),
                "length": ck.length.cpu().numpy(), "valid": ck.valid.cpu().numpy(),
                "p": ck.p.float().cpu().numpy()}


def run(entry: dict, raw: np.ndarray, sfreq: float, names: list[str], offset_s: float, line_freq: float) -> dict:
    """One window through the model; see API.md, /api/model/run. raw: float32 [C, n] microvolts covering
    [t0 - offset_s, ...]; the window is window_s seconds from offset_s into it. The reply's t0 and model id are
    the caller's to fill in."""
    t_start = time.perf_counter()
    notes = []
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[0] != len(names):
        raise ValueError(f"raw must be [channels, samples] with one name per channel, not {raw.shape} for "
                         f"{len(names)} names")
    plan = read_plan(entry)
    window_s = plan["window_s"]
    sel = map_channels(names)
    if len(sel["use"]) < 2:
        raise ValueError(f"fewer than 2 channels the model knows (usable: {sel['model_names'] or 'none'}; "
                         f"recorded: {', '.join(names[:12])}{'...' if len(names) > 12 else ''})")
    if sel["note"]:
        notes.append(sel["note"])

    device = _device(entry)
    net, cfg = _cached_model(entry, device)
    m = cfg.model
    if m.spatial != "channel":
        raise ValueError(f"model.spatial={m.spatial}: its tokens are channel groups, which the viewer does not show")
    sf = model_sfreq()
    frame_s = m.frame_stride / sf
    n_win = int(round(window_s * sf))

    x = condition(raw[sel["use"]], float(sfreq), float(line_freq or 0), sf)
    i0 = max(0, int(round(offset_s * sf)))
    win = x[:, i0:i0 + n_win]
    have = win.shape[1]
    if have < n_win:
        win = np.pad(win, ((0, 0), (0, n_win - have)))
        notes.append(f"only {have / sf:.2f} s of signal: the last {(n_win - have) / sf:.2f} s are zeros")
    win = np.ascontiguousarray(win, dtype=np.float32)

    t_model = time.perf_counter()
    try:
        res = _forward(net, win, sel["ids"], device)
    except (RuntimeError, NotImplementedError, TypeError) as ex:
        if device != "mps":
            raise
        notes.append(f"mps failed ({type(ex).__name__}: {str(ex)[:120]}); ran on cpu")
        _drop_cached(entry, device)
        device = "cpu"
        net, cfg = _cached_model(entry, device)
        t_model = time.perf_counter()
        res = _forward(net, win, sel["ids"], device)
    model_ms = (time.perf_counter() - t_model) * 1000

    z, start, length, valid, p = res["z"], res["start"], res["length"], res["valid"], res["p"]
    learned = m.chunking == "dynamic" and not m.cut_mode
    rows = []
    for r, (name, ch_name) in enumerate(zip([names[i] for i in sel["use"]], sel["model_names"])):
        rows.append({"channel": name, "model_channel": ch_name,
                     "edges_s": edges_from_chunks(start[r], length[r], valid[r], frame_s),
                     "change": token_change(z[r], valid[r]),
                     "p": [float(round(v, 4)) for v in p[r]] if learned else None})
    grids = [(start[r][valid[r]].tolist(), length[r][valid[r]].tolist()) for r in range(len(rows))]
    shared = all(g == grids[0] for g in grids)
    change_all = None
    if shared:
        v0 = valid[0]
        change_all = {"edges_s": rows[0]["edges_s"], "change": token_change(z[:, v0].mean(0))}
    if m.cut_mode:
        cuts = m.cut_mode
        notes.append("cut chunks shown (what the context encoder reads); the predictor and decoder use a 16-frame "
                     "(%.2f s) grid" % (16 * frame_s))
    else:
        cuts = "learned" if m.chunking == "dynamic" else "fixed"
    return {"model": entry.get("id"), "window_s": window_s, "cuts": cuts, "shared_across_channels": shared,
            "rows": rows, "change_all": change_all, "skipped": sel["skipped"],
            "elapsed_ms": int(round((time.perf_counter() - t_start) * 1000)), "model_ms": int(round(model_ms)),
            "device": device, "note": "; ".join(notes)}
