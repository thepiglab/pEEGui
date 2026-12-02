"""Montage math and electrode naming (eegview/montage.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eegview import montage  # noqa: E402
from eegview.montage import TEN_TWENTY, apply, build, guess_kind, normalize_name, parse_label  # noqa: E402

CHB = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4",
       "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ", "P7-T7", "T7-FT9", "FT9-FT10", "FT10-T8",
       "T8-P8"]


def potentials(names, n=500, seed=0):
    rng = np.random.default_rng(seed)
    return {e: rng.standard_normal(n) * 30 for e in names}


def test_names_and_aliases():
    assert normalize_name("EEG FP1-REF") == "FP1"
    assert normalize_name("EEG T7") == "T3" and normalize_name("P8") == "T6" and normalize_name("Fc5.") == "FC5"
    assert normalize_name("EEG C3-M2") == "C3"  # a mastoid reference suffix is stripped like -REF
    assert parse_label("EEG Fp1-REF") == ("FP1", "REF")
    assert parse_label("EEG T7-LE") == ("T3", "LE")
    assert parse_label("FP1-F7") == ("FP1", "F7")
    assert parse_label("T8-P8-0") == ("T4", "T6")
    assert parse_label("EEG Cz") == ("CZ", "")
    assert parse_label("EEG C3-M2") == ("C3", "M2")
    assert parse_label("ECG") is None and parse_label("-") is None
    kinds = {"EEG Fp1-REF": "eeg", "FP1-F7": "eeg", "EEG EKG1-REF": "ecg", "ECG ECG": "ecg", "EKG EKG": "ecg",
             "EOG horizontal": "eog", "EOG E1-M2": "eog", "LOC-A2": "eog", "EMG submental": "emg", "EMG chin": "emg",
             "Resp oro-nasal": "other", "Temp rectal": "other", "SpO2": "other", "EEG PHOTIC-REF": "other",
             "Event marker": "other", "Fc5.": "eeg", "EEG Fpz-Cz": "eeg"}
    assert {k: guess_kind(k) for k in kinds} == kinds


def test_referential_to_banana_equals_differences():
    names = TEN_TWENTY + ["A1", "A2"]
    v = potentials(names + ["REF"])
    labels = [f"EEG {e.title()}-REF" for e in names] + ["ECG"]
    kinds = [guess_kind(lab) for lab in labels]
    x = np.stack([v[e] - v["REF"] for e in names] + [v["FP1"] * 0 + 7.0])
    for mid in ("banana", "transverse", "tcp"):
        m = build(labels, kinds, mid)
        assert m.available and not m.missing
        y = apply(m.matrix, x)
        for row, ch in zip(y, m.channels):
            if ch["kind"] == "eeg":
                a, b = ch["name"].split("-")
                assert np.allclose(row, v[a] - v[b], atol=1e-3)
        assert m.channels[-1]["name"] == "ECG" and np.allclose(y[-1], 7.0)  # passed through unchanged
    assert [c["name"] for c in build(labels, kinds, "tcp").channels[:22]] == ["-".join(p) for p in montage.TCP_22]
    assert len(build(labels, kinds, "banana").channels) == 18 + 1


def test_bipolar_chain_derivation():
    """CHB-MIT records a longitudinal bipolar montage; transverse pairs come from chains of recorded pairs."""
    el = ["FP1", "F7", "T3", "T5", "O1", "F3", "C3", "P3", "FP2", "F4", "C4", "P4", "O2", "F8", "T4", "T6", "FZ", "CZ",
          "PZ", "FT9", "FT10"]
    v = potentials(el)
    alias = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
    x = np.stack([v[alias.get(a, a)] - v[alias.get(b, b)] for a, b in (lab.split("-") for lab in CHB)])
    kinds = ["eeg"] * len(CHB)
    m = build(CHB, kinds, "transverse")
    names = [c["name"] for c in m.channels]
    assert "FP1-FP2" in names and "T3-C3" in names  # across hemispheres through FT9-FT10
    assert "F3-FZ" in m.missing  # the midline chain is not connected to the rest
    y = apply(m.matrix, x)
    for row, nm in zip(y, names):
        a, b = nm.split("-")
        assert np.allclose(row, v[a] - v[b], atol=1e-3)
    # recorded pairs are used directly, and a reversed recorded pair as its negative
    b = build(CHB, kinds, "banana")
    assert np.count_nonzero(b.matrix[0]) == 1
    r = build(["F7-FP1", "T3-F7"], ["eeg", "eeg"], "banana")
    assert not r.available and "only 2 of 18" in r.why


def test_average_reference_sums_to_zero_and_excludes_ears():
    names = TEN_TWENTY + ["A1", "A2"]
    v = potentials(names + ["REF"], seed=3)
    labels = [f"EEG {e}-REF" for e in names] + ["EOG LOC"]
    kinds = [guess_kind(lab) for lab in labels]
    x = np.stack([v[e] - v["REF"] for e in names] + [np.ones(500)])
    m = build(labels, kinds, "avg")
    assert m.available
    y = apply(m.matrix, x)
    chn = [c["name"] for c in m.channels]
    scalp = [i for i, c in enumerate(chn) if c in TEN_TWENTY]
    assert len(scalp) == 19
    assert np.allclose(y[scalp].sum(0), 0, atol=1e-2)
    mean = np.mean([v[e] for e in TEN_TWENTY], axis=0)
    assert np.allclose(y[chn.index("A1")], v["A1"] - mean, atol=1e-3)  # ears re-referenced, not in the mean
    assert chn[-1] == "EOG LOC" and np.allclose(y[-1], 1.0)


def test_average_from_bipolar_and_unavailable():
    el = ["FP1", "F7", "T3", "T5", "O1", "F3", "C3", "P3", "FP2", "F4", "C4", "P4", "O2", "F8", "T4", "T6", "FT9",
          "FT10"]
    v = potentials(el, seed=5)
    alias = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
    labs = [lab for lab in CHB if "Z" not in lab]
    x = np.stack([v[alias.get(a, a)] - v[alias.get(b, b)] for a, b in (lab.split("-") for lab in labs)])
    m = build(labs, ["eeg"] * len(labs), "avg")
    assert m.available
    y = apply(m.matrix, x)
    mean = np.mean([v[e] for e in el], axis=0)
    for row, c in zip(y, m.channels):
        assert np.allclose(row, v[c["name"]] - mean, atol=1e-3)
    few = build(["EEG C3-REF", "EEG C4-REF"], ["eeg", "eeg"], "avg")
    assert not few.available and few.channels == [] and few.why
    d = few.describe()
    assert d["available"] is False and d["channels"] == [] and d["why"]


def test_two_references_do_not_mix():
    labels = ["EEG C3-M2", "EEG C4-M1", "EEG O1-M2"]
    m = build(labels, ["eeg"] * 3, "banana")
    assert not m.available
    with pytest.raises(KeyError):
        build(labels, ["eeg"] * 3, "nope")


def test_apply_nan_only_where_used():
    mat = np.array([[1, -1, 0], [0, 1, -1]], np.float32)
    x = np.array([[1, 2], [3, np.nan], [5, 6]], np.float32)
    y = apply(mat, x)
    assert y[0, 0] == -2 and np.isnan(y[0, 1]) and y[1, 0] == -2 and np.isnan(y[1, 1])
    mat2 = np.array([[1, 0, -1]], np.float32)
    assert apply(mat2, x).tolist() == [[-4, -4]]  # NaN in an unused channel does not leak
