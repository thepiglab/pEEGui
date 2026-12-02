"""Annotation adapters (eegview/annotations/) against small fixtures in each documented format."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_edf import write_edf  # noqa: E402

from eegview.service import Service  # noqa: E402

SAMPLES = Path.home() / ".local" / "share" / "eegview" / "samples"


def edf(path: Path, seconds: int = 60, fs: int = 10, start=("01.01.16", "19.39.33"), labels=("EEG Fp1",), **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_edf(path, [{"label": lab, "fs": fs, "data": np.zeros(seconds * fs)} for lab in labels],
                     start=start, **kw)


def tracks(root: Path, rid: str, ann: list, fmt: str = "edf", **extra) -> dict:
    entry = {"id": "t", "format": fmt, "root": str(root), "annotations": ann, **extra}
    res, _ = Service().handle("annotations", entry, {"rec": rid})
    return res


def test_chbmit(tmp_path):
    edf(tmp_path / "chb01" / "chb01_03.edf", 3600, 1)
    edf(tmp_path / "chb01" / "chb01_04.edf", 60, 1)
    (tmp_path / "chb01" / "chb01-summary.txt").write_text(
        "Data Sampling Rate: 256 Hz\n\nFile Name: chb01_03.edf\nFile Start Time: 13:43:04\nNumber of Seizures in "
        "File: 2\nSeizure 1 Start Time: 2996 seconds\nSeizure 1 End Time: 3036 seconds\nSeizure Start Time: 3100\n"
        "Seizure End Time: 3110\n\nFile Name: chb01_04.edf\nNumber of Seizures in File: 0\n")
    r = tracks(tmp_path, "chb01/chb01_03.edf", ["chbmit"])
    (t,) = r["tracks"]
    assert t["kind"] == "intervals" and t["source"] == "chb01-summary.txt" and t["labels"] == ["seizure"]
    assert [(i["t0"], i["t1"]) for i in t["items"]] == [(2996, 3036), (3100, 3110)]
    r = tracks(tmp_path, "chb01/chb01_04.edf", ["chbmit"])
    assert r["tracks"][0]["items"] == []


def test_siena_typos_and_midnight(tmp_path):
    edf(tmp_path / "PN05" / "PN05-2.edf", 3600, 1, start=("01.01.16", "23.50.00"))
    edf(tmp_path / "PN05" / "PN05-3.edf", 3600, 1, start=("01.01.16", "08.00.00"))
    (tmp_path / "PN05" / "Seizures-list-PN05.txt").write_text(
        "Patient id: PN05\r\n\r\nSeizure n 1\r\nFile name: PN05-2.edf\r\nRegistration start time: 23.50.00\r\n"
        "Registration end time:  00.50.00\r\nSeizure start time: 23.55.10\r\nSeizure end time: 23.56.00\r\n\r\n"
        "Seizure n 2\r\nFile name: PN05-2.edf\r\nRegistration start time:23.50.00\r\nStart time: 00.05.10\r\n"
        "End time:  00.06.40\r\n\r\nSeizure n 3\r\nFile name: PN05-3.edf\r\nRegistration start time: 07.59.30\r\n"
        "Seizure start time: 08:10:30\r\nSeizure end time: 08:11:00\r\n")
    (t,) = tracks(tmp_path, "PN05/PN05-2.edf", ["siena"])["tracks"]
    assert [(i["t0"], i["t1"]) for i in t["items"]] == [(310, 360), (910, 1000)]
    (t,) = tracks(tmp_path, "PN05/PN05-3.edf", ["siena"])["tracks"]
    assert [(i["t0"], i["t1"]) for i in t["items"]] == [(660, 690)]  # from the registration start, not the header


def test_helsinki(tmp_path):
    edf(tmp_path / "eeg2.edf", 20, 1)
    a = "1,2,3\n" + "\n".join(f"0,{int(4 <= s < 10)},0" for s in range(20)) + "\n"
    b = "1,2,3\n" + "\n".join(f"0,{int(5 <= s < 12)},0" for s in range(20)) + "\n"
    c = "1,2,3\n" + "\n".join(f"0,{int(3 <= s < 8)},0" for s in range(20)) + "\n"
    (tmp_path / "annotations_2017_A_fixed.csv").write_text(a)
    (tmp_path / "annotations_2017_B.csv").write_text(b)
    (tmp_path / "annotations_2017_C.csv").write_text(c)
    r = tracks(tmp_path, "eeg2.edf", ["helsinki"])
    got = {t["id"]: [(i["t0"], i["t1"]) for i in t["items"]] for t in r["tracks"]}
    assert got == {"annotator-a": [(4, 10)], "annotator-b": [(5, 12)], "annotator-c": [(3, 8)],
                   "consensus": [(5, 8)]}


def test_hmc(tmp_path):
    edf(tmp_path / "SN001.edf", 200, 1)
    (tmp_path / "SN001_sleepscoring.txt").write_text(
        "Date, Time, Recording onset, Duration, Annotation, Linked channel\n"
        "2001-01-01, 22:00:00, 0.0, 0.0, Lights off, \n"
        "2001-01-01, 22:00:00, 0.0, 30.0, Sleep stage W, \n"
        "2001-01-01, 22:00:30, 30.0, 30.0, Sleep stage W, \n"
        "2001-01-01, 22:01:00, 60.0, 30.0, Sleep stage N1, \n"
        "2001-01-01, 22:01:10, 70.0, 5.0, Arousal, EEG C4-M1\n"
        "2001-01-01, 22:01:30, 90.0, 30.0, Sleep stage R, \n")
    r = tracks(tmp_path, "SN001.edf", ["hmc"], exclude=["*_sleepscoring.edf"])
    st, ev = r["tracks"]
    assert st["kind"] == "stages" and st["labels"] == ["W", "R", "N1", "N2", "N3"]
    assert [(i["t0"], i["t1"], i["label"]) for i in st["items"]] == [(0, 60, "W"), (60, 90, "N1"), (90, 120, "R")]
    assert ev["kind"] == "events" and ev["items"][1] == {"t0": 70, "t1": 75, "label": "Arousal",
                                                          "channel": "EEG C4-M1"}


def test_sleep_edf(tmp_path):
    edf(tmp_path / "SC4001E0-PSG.edf", 300, 1, start=("24.04.89", "16.13.00"))
    edf(tmp_path / "SC4001EC-Hypnogram.edf", 1, 1, start=("24.04.89", "16.13.00"), ann_spr=200, annotations=[
        (0, 60, "Sleep stage W"), (60, 30, "Sleep stage 1"), (90, 30, "Sleep stage 3"), (120, 30, "Sleep stage 4"),
        (150, 30, "Movement time"), (180, 30, "Sleep stage R"), (210, 30, "Sleep stage ?")])
    entry_ex = ["*Hypnogram*"]
    r = tracks(tmp_path, "SC4001E0-PSG.edf", ["sleep-edf"], exclude=entry_ex)
    (t,) = r["tracks"]
    assert t["labels"] == ["W", "R", "N1", "N2", "N3", "?"]
    assert [(i["t0"], i["t1"], i["label"]) for i in t["items"]] == [
        (0, 60, "W"), (60, 90, "N1"), (90, 150, "N3"), (150, 180, "?"), (180, 210, "R"), (210, 240, "?")]


def test_edf_plus_always_on(tmp_path):
    edf(tmp_path / "a.edf", 10, 10, annotations=[(1.0, 0, "T0"), (2.0, 4.0, "T1")], plus=True)
    r = tracks(tmp_path, "a.edf", [])
    (t,) = r["tracks"]
    assert t["id"] == "edf-annotations" and [(i["t0"], i["t1"], i["label"]) for i in t["items"]] == [
        (1, 1, "T0"), (2, 6, "T1")]


def test_edf_plus_sleep_stages_as_hypnogram(tmp_path):
    anns = [(0.0, 30.0, "Sleep stage W"), (30.0, 30.0, "Sleep stage W"), (60.0, 30.0, "Sleep stage 1"),
            (90.0, 30.0, "Sleep stage 4"), (100.0, 0, "Lights on"), (120.0, 30.0, "Sleep stage R")]
    edf(tmp_path / "n.edf", 150, 10, annotations=anns, plus=True, ann_spr=100)
    r = tracks(tmp_path, "n.edf", [])
    st, ev = r["tracks"]
    assert st["kind"] == "stages" and st["labels"] == ["W", "R", "N1", "N2", "N3"]
    got = [(i["t0"], i["t1"], i["label"]) for i in st["items"]]
    assert got == [(0, 60, "W"), (60, 90, "N1"), (90, 120, "N3"), (120, 150, "R")]
    assert [i["label"] for i in ev["items"]] == ["Lights on"]
    # one stage label alone is an ordinary event
    edf(tmp_path / "m.edf", 60, 10, annotations=[(5.0, 30.0, "Sleep stage 2"), (8.0, 0, "x")], plus=True)
    (t,) = tracks(tmp_path, "m.edf", [])["tracks"]
    assert t["kind"] == "events" and [i["label"] for i in t["items"]] == ["Sleep stage 2", "x"]


def test_edf_plus_aasm_stage_labels_as_hypnogram(tmp_path):
    """HMC writes AASM labels: Sleep stage W/N1/N2/N3/R."""
    anns = [(0.0, 30.0, "Sleep stage W"), (30.0, 30.0, "Sleep stage N1"), (60.0, 30.0, "Sleep stage N2"),
            (90.0, 30.0, "Sleep stage N2"), (120.0, 30.0, "Sleep stage N3"), (150.0, 30.0, "Sleep stage R")]
    edf(tmp_path / "h.edf", 180, 10, annotations=anns, plus=True, ann_spr=100)
    (st,) = tracks(tmp_path, "h.edf", [])["tracks"]
    assert st["kind"] == "stages" and st["labels"] == ["W", "R", "N1", "N2", "N3"]
    assert [(i["t0"], i["t1"], i["label"]) for i in st["items"]] == [
        (0, 30, "W"), (30, 60, "N1"), (60, 120, "N2"), (120, 150, "N3"), (150, 180, "R")]


def test_tuh_formats(tmp_path):
    stem = "aaaaaaac_s001_t000"
    edf(tmp_path / "edf" / f"{stem}.edf", 60, 1, labels=("EEG FP1-REF",))
    d = tmp_path / "edf"
    (d / f"{stem}.csv").write_text(
        "# version = csv_v1.0.0\n# bname = x\n# duration = 60.00 secs\n\n"
        "channel,start_time,stop_time,label,confidence\nFP1-F7,0.0000,10.0000,bckg,1.0000\n"
        "FP1-F7,10.0000,20.5000,seiz,1.0000\nF7-T3,12.0000,20.0000,seiz,0.9000\n")
    (d / f"{stem}.csv_bi").write_text(
        "# version = csv_v1.0.0\n\nchannel,start_time,stop_time,label,confidence\nTERM,0.0,10.0,bckg,1.0\n"
        "TERM,10.0,20.5,seiz,1.0\nTERM,20.5,60.0,bckg,1.0\n")
    (d / f"{stem}.tse").write_text("version = tse_v1.0.0\n\n0.0000 10.0000 bckg 1.0000\n10.0000 20.5000 seiz 1.0\n")
    (d / f"{stem}.rec").write_text("0,15.0,16.0,1\n16,30.0,31.0,4\n3,40.0,41.0,6\n")
    r = tracks(tmp_path, f"edf/{stem}.edf", ["tuh"])
    by = {t["id"]: t for t in r["tracks"]}
    assert set(by) == {"tuh-events", "tuh-seizures", "tuh-rec"}
    assert [(i["t0"], i["label"], i.get("channel")) for i in by["tuh-events"]["items"]] == [
        (10, "seiz", "FP1-F7"), (12, "seiz", "F7-T3")]
    assert by["tuh-seizures"]["kind"] == "intervals" and [(i["t0"], i["t1"]) for i in
                                                          by["tuh-seizures"]["items"]] == [(10, 20.5)]
    assert [(i["label"], i["channel"]) for i in by["tuh-rec"]["items"]] == [("spsw", "FP1-F7"), ("eyem", "C3-P3")]
    # .tse alone (no .csv_bi)
    (d / f"{stem}.csv_bi").unlink()
    r = tracks(tmp_path, f"edf/{stem}.edf", ["tuh"])
    assert next(t for t in r["tracks"] if t["id"] == "tuh-seizures")["source"] == f"{stem}.tse"


# ---- TUH corpora: hand-written snippets in the layouts the corpora's AAREADME.txt files document ----

CSV_HEAD = ("# version = csv_v1.0.0\n# bname = {b}\n# duration = 120.0000 secs\n"
            "# montage_file = 01_tcp_ar_montage.txt\n#\nchannel,start_time,stop_time,label,confidence\n")
TCP_LABELS = ("EEG FP1-REF", "EEG F7-REF", "EEG T3-REF", "EEG T5-REF", "EEG O1-REF", "EEG FP2-REF", "EEG F8-REF",
              "EEG T4-REF", "EEG T6-REF", "EEG O2-REF", "EEG A1-REF", "EEG A2-REF", "EEG C3-REF", "EEG CZ-REF",
              "EEG C4-REF", "EEG F3-REF", "EEG P3-REF", "EEG F4-REF", "EEG P4-REF")


def tuh_edf(path: Path, seconds: int = 120):
    return edf(path, seconds, 1, labels=TCP_LABELS)


def test_tuh_parsers_and_label_names():
    from eegview.annotations import tuh
    rows = tuh.parse_csv(CSV_HEAD.format(b="x") + "FP1-F7,1.5,2.5,eyem_musc,1.0000\nTERM,3,4,seiz,0.5\nbad,line\n")
    assert rows == [("FP1-F7", {"t0": 1.5, "t1": 2.5, "label": "eyem_musc", "confidence": 1.0}),
                    ("TERM", {"t0": 3.0, "t1": 4.0, "label": "seiz", "confidence": 0.5})]
    assert tuh.parse_csv("# only comments\n") == []
    assert tuh.parse_tse("version = tse_v1.0.0\n\n91.0000 101.0000 slow 1.0000\n5 6 seiz\n") == [
        {"t0": 91.0, "t1": 101.0, "label": "slow", "confidence": 1.0}, {"t0": 5.0, "t1": 6.0, "label": "seiz"}]
    # .rec: the channel index is 0-based into the README's TCP order; 8 = A1-T3, 13 = T4-A2, 21 = P4-O2
    rec = tuh.parse_rec("8,1.0,2.0,1\n13,2.0,3.0,2\n21,3.0,4.0,3\n22,4.0,5.0,4\n0,5.0,6.0,9\nx,1,2,3\n")
    assert [(i.get("channel"), i["label"]) for i in rec] == [("A1-T3", "spsw"), ("T4-A2", "gped"), ("P4-O2", "pled"),
                                                             (None, "eyem"), ("FP1-F7", "9")]
    assert tuh.describe("eyem_musc") == "eye movement + muscle" and tuh.describe("fnsz") == "focal non-specific seizure"
    assert tuh.describe("zzzz") == "zzzz"
    runs = tuh.merge_runs([{"t0": 0.2, "t1": 1.2, "label": "artf", "channel": "FP1-F3"},
                           {"t0": 1.2, "t1": 2.2, "label": "artf", "channel": "FP1-F3"},
                           {"t0": 2.2, "t1": 3.2, "label": "eyem", "channel": "FP1-F3"},
                           {"t0": 5.0, "t1": 6.0, "label": "artf", "channel": "FP1-F3"},
                           {"t0": 1.2, "t1": 2.2, "label": "artf", "channel": "FP2-F4"}])
    assert sorted((r["channel"], r["label"], r["t0"], r["t1"], r["windows"]) for r in runs) == [
        ("FP1-F3", "artf", 0.2, 2.2, 2), ("FP1-F3", "artf", 5.0, 6.0, 1), ("FP1-F3", "eyem", 2.2, 3.2, 1),
        ("FP2-F4", "artf", 1.2, 2.2, 1)]
    assert tuh.path_labels("edf/eval/abnormal/01_tcp_ar/s_t000.edf") == {
        "split": "eval", "abnormal": "abnormal", "montage": "01_tcp_ar"}
    assert tuh.path_labels("01_no_epilepsy/subj/s001_2010/03_tcp_ar_a/s_t000.edf") == {
        "epilepsy": "no_epilepsy", "montage": "03_tcp_ar_a"}
    assert tuh.path_labels("edf/train/normal.edf") == {"split": "train"}  # the file name is not a label


def test_tusz(tmp_path):
    d = tmp_path / "edf" / "dev" / "subj" / "s001_2010" / "01_tcp_ar"
    b = "subj_s001_t000"
    tuh_edf(d / f"{b}.edf")
    (d / f"{b}.csv").write_text(CSV_HEAD.format(b=b) + "FP1-F7,0.0000,10.0000,bckg,1.0000\n"
                                "FP1-F7,10.0000,40.0000,fnsz,1.0000\nT4-A2,12.0000,40.0000,fnsz,1.0000\n"
                                "fp2-f8,60.0000,70.0000,gnsz,1.0000\n")
    (d / f"{b}.csv_bi").write_text(CSV_HEAD.format(b=b) + "TERM,0.0000,10.0000,bckg,1.0000\n"
                                   "TERM,10.0000,40.0000,seiz,1.0000\nTERM,40.0000,60.0000,bckg,1.0000\n"
                                   "TERM,60.0000,70.0000,seiz,1.0000\n")
    by = {t["id"]: t for t in tracks(tmp_path, f"edf/dev/subj/s001_2010/01_tcp_ar/{b}.edf", ["tusz"])["tracks"]}
    assert list(by) == ["tusz-seizures", "tusz-channels"]
    sz = by["tusz-seizures"]
    assert sz["kind"] == "intervals" and sz["source"] == f"{b}.csv_bi" and sz["labels"][0] == "seiz"
    assert [(i["t0"], i["t1"], i["label"]) for i in sz["items"]] == [(10, 40, "seiz"), (60, 70, "seiz")]
    ch = by["tusz-channels"]
    assert ch["kind"] == "events" and "bckg" not in [i["label"] for i in ch["items"]]
    assert [(i["t0"], i["label"], i["channel"]) for i in ch["items"]] == [
        (10, "fnsz", "FP1-F7"), (12, "fnsz", "T4-A2"), (60, "gnsz", "FP2-F8")]
    assert ch["items"][0]["text"] == "focal non-specific seizure" and ch["items"][0]["confidence"] == 1.0
    assert ch["labels"][:3] == ["seiz", "fnsz", "gnsz"]  # fixed order: the same colours in every recording


def test_tuar(tmp_path):
    d = tmp_path / "edf" / "02_tcp_le"
    b = "subj_s002_t001"
    edf(d / f"{b}.edf", 120, 1, labels=tuple(lab.replace("-REF", "-LE") for lab in TCP_LABELS))
    (d / f"{b}.csv").write_text(CSV_HEAD.format(b=b) + "FP1-F7,22.9737,30.0688,eyem,1.000000\n"
                                "T3-C3,31.0,33.5,musc_elec,1.000000\nFP2-F8,40.0,41.0,elpp,1.000000\n")
    (d / f"{b}_seiz.csv").write_text(CSV_HEAD.format(b=b + "_seiz") + "FP1-F7,0.0,78.7,bckg,1.0\n"
                                     "FP1-F7,78.7,100.0,cpsz,1.0\n")
    r = tracks(tmp_path, f"edf/02_tcp_le/{b}.edf", ["tuar"])
    by = {t["id"]: t for t in r["tracks"]}
    assert list(by) == ["tuar-artifacts", "tuar-seizures"] and not r["notes"]
    art = by["tuar-artifacts"]
    assert art["kind"] == "events" and art["source"] == f"{b}.csv"
    assert [(i["label"], i["channel"], i["text"]) for i in art["items"]] == [
        ("eyem", "FP1-F7", "eye movement"), ("musc_elec", "T3-C3", "muscle + electrode artifact (pop, static or lead)"),
        ("elpp", "FP2-F8", "electrode pop")]
    assert [(i["t0"], i["t1"], i["label"]) for i in by["tuar-seizures"]["items"]] == [(78.7, 100.0, "cpsz")]
    # a recording without the seizure file has the artifact track only
    (d / f"{b}_seiz.csv").unlink()
    assert [t["id"] for t in tracks(tmp_path, f"edf/02_tcp_le/{b}.edf", ["tuar"])["tracks"]] == ["tuar-artifacts"]


def test_tusl(tmp_path):
    d = tmp_path / "edf" / "subj" / "s007_2013" / "01_tcp_ar"
    b = "subj_s007_t000"
    tuh_edf(d / f"{b}.edf", 700)
    agg = "version = tse_v1.0.0\n\n91.0000 101.0000 slow 1.0000\n183.0000 193.0000 bckg 1.0000\n" \
          "654.0000 664.0000 seiz 1.0000\n"
    (d / f"{b}.tse_agg").write_text(agg)
    (d / f"{b}_00.tse").write_text("version = tse_v1.0.0\n\n91.0000 101.0000 slow 1.0000\n")
    (d / f"{b}_01.tse").write_text("version = tse_v1.0.0\n\n654.0000 664.0000 seiz 1.0000\n")
    rows = "".join(f"{ch},91.0000,101.0000,slow,1.0000\n" for ch in ("FP1-F7", "F7-T3", "T3-T5"))
    (d / f"{b}.csv").write_text(CSV_HEAD.format(b=b + "_00") + rows)
    rid = f"edf/subj/s007_2013/01_tcp_ar/{b}.edf"
    (t,) = tracks(tmp_path, rid, ["tusl"])["tracks"]
    assert t["kind"] == "intervals" and t["source"] == f"{b}.tse_agg" and t["labels"] == ["slow", "seiz", "bckg"]
    assert [(i["t0"], i["t1"], i["label"]) for i in t["items"]] == [(91, 101, "slow"), (183, 193, "bckg"),
                                                                     (654, 664, "seiz")]
    assert t["items"][1]["text"] == "complex background"  # bckg is a chosen sample here, so it is kept
    # the misspelt aggregate of v2.0.1 is read the same way
    (d / f"{b}.tse_agg").rename(d / f"{b}.tse_ag")
    (t,) = tracks(tmp_path, rid, ["tusl"])["tracks"]
    assert t["source"] == f"{b}.tse_ag" and len(t["items"]) == 3
    # without an aggregate, the per-sample .tse files are joined
    (d / f"{b}.tse_ag").unlink()
    (t,) = tracks(tmp_path, rid, ["tusl"])["tracks"]
    assert t["source"].startswith(f"{b}_NN.tse") and [i["label"] for i in t["items"]] == ["slow", "seiz"]
    # and without those, the per-channel csv collapses to its distinct intervals
    for n in (f"{b}_00.tse", f"{b}_01.tse"):
        (d / n).unlink()
    (t,) = tracks(tmp_path, rid, ["tusl"])["tracks"]
    assert t["source"] == f"{b}.csv" and [(i["t0"], i["label"]) for i in t["items"]] == [(91, "slow")]
    assert "channel" not in t["items"][0]


def test_tuev(tmp_path):
    d = tmp_path / "edf" / "train" / "subj"
    b = "subj_00000011"
    tuh_edf(d / f"{b}.edf", 60)
    for k in range(22):
        (d / f"{b}_ch{k:03d}.lab").write_text("0 100000 bckg\n")  # the per-channel files are ignored
    (d / f"{b}.rec").write_text("14,1.2,2.2,5\n14,15.0,16.0,6\n14,0.2,1.2,5\n0,30.0,31.0,4\n0,31.0,32.0,4\n"
                                "13,40.0,41.0,1\n8,40.0,41.0,3\n")
    (t,) = tracks(tmp_path, f"edf/train/subj/{b}.edf", ["tuev"])["tracks"]
    assert t["id"] == "tuev" and t["kind"] == "events" and t["source"] == f"{b}.rec"
    assert t["labels"] == ["spsw", "gped", "pled", "eyem", "artf"]
    assert [(i["t0"], i["t1"], i["label"], i["channel"], i["windows"]) for i in t["items"]] == [
        (0.2, 2.2, "artf", "FP1-F3", 2), (30.0, 32.0, "eyem", "FP1-F7", 2), (40.0, 41.0, "pled", "A1-T3", 1),
        (40.0, 41.0, "spsw", "T4-A2", 1)]
    assert t["items"][0]["text"] == "artifact"
    # eval names (bckg_032_a_.edf) work the same way
    e = tmp_path / "edf" / "eval" / "032"
    tuh_edf(e / "bckg_032_a_.edf", 60)
    (e / "bckg_032_a_.rec").write_text("4,10.0,11.0,4\n")
    (t,) = tracks(tmp_path, "edf/eval/032/bckg_032_a_.edf", ["tuev"])["tracks"]
    assert [(i["label"], i["channel"]) for i in t["items"]] == [("eyem", "FP2-F8")]


def test_tuab_and_tuep_labels_from_the_path(tmp_path):
    rid = "edf/train/abnormal/01_tcp_ar/subj_s003_t001.edf"
    tuh_edf(tmp_path / rid, 90)
    (t,) = tracks(tmp_path, rid, ["tuab"])["tracks"]
    assert t["id"] == "tuab" and t["kind"] == "intervals" and t["bands"] is False and t["source"] == "path"
    assert t["items"] == [{"t0": 0.0, "t1": 90.0, "label": "abnormal", "text": "abnormal (train set)"}]
    rid = "edf/eval/normal/01_tcp_ar/subj_s001_t000.edf"
    tuh_edf(tmp_path / rid, 30)
    (t,) = tracks(tmp_path, rid, ["tuab"])["tracks"]
    assert t["items"][0]["label"] == "normal" and t["items"][0]["text"] == "normal (eval set)"

    rid = "01_no_epilepsy/subj/s001_2010/02_tcp_le/subj_s001_t000.edf"
    tuh_edf(tmp_path / rid, 30)
    (t,) = tracks(tmp_path, rid, ["tuep", "tusz"])["tracks"]  # no csv files: the path label only
    assert t["id"] == "tuep" and t["items"][0]["label"] == "no_epilepsy" and t["items"][0]["text"] == "no epilepsy"
    rid = "00_epilepsy/subj/s002_2011/01_tcp_ar/subj_s002_t001.edf"
    tuh_edf(tmp_path / rid, 120)
    (tmp_path / rid).with_suffix(".csv_bi").write_text(CSV_HEAD.format(b="x") + "TERM,5.0,25.0,seiz,1.0\n")
    r = tracks(tmp_path, rid, ["tuep", "tusz"])
    assert [t["id"] for t in r["tracks"]] == ["tuep", "tusz-seizures"]
    assert r["tracks"][0]["items"][0]["label"] == "epilepsy"
    # a path without the label gives no track (and no error)
    tuh_edf(tmp_path / "other" / "x.edf", 10)
    assert tracks(tmp_path, "other/x.edf", ["tuab", "tuep"]) == {"tracks": [], "notes": []}


def test_default_montage_from_the_registry(tmp_path):
    tuh_edf(tmp_path / "a.edf", 10)
    edf(tmp_path / "b.edf", 10, 1, labels=("EEG C3", "EEG C4"))
    svc = Service()
    entry = {"id": "t", "format": "edf", "root": str(tmp_path), "montage": "tcp"}
    assert svc.handle("recording", entry, {"rec": "a.edf"})[0]["default_montage"] == "tcp"
    assert svc.handle("recording", entry, {"rec": "b.edf"})[0]["default_montage"] == "raw"  # cannot form TCP
    entry = {"id": "u", "format": "edf", "root": str(tmp_path)}
    assert svc.handle("recording", entry, {"rec": "a.edf"})[0]["default_montage"] == "raw"


def test_nmt_events(tmp_path):
    edf(tmp_path / "edf" / "Abnormal EDF Files" / "0000012.edf", 600, 1, start=("01.01.20", "13.10.00"))
    edf(tmp_path / "edf" / "Normal EDF Files" / "0000013.edf", 60, 1, start=("01.01.20", "09.00.00"))
    c = tmp_path / "csv" / "SW & SSW CSV Files"
    c.mkdir(parents=True)
    (c / "12.csv").write_text(
        "Gender,Age,File Start,Start time,End time,Channel names,Comment\n"
        "M,30,13:10:00,13:11:36:500,13:11:38,F7 T3,Spike and wave\n"
        ",,,13:15:00,13:15:01.250,FP2-F8,sharp wave\n,,,,,,\n")
    r = tracks(tmp_path, "edf/Abnormal EDF Files/0000012.edf", ["nmt-events"])
    (t,) = r["tracks"]
    assert [(i["t0"], i["t1"], i["label"], i["channel"]) for i in t["items"]] == [
        (96.5, 98.0, "spike_wave", "F7"), (300.0, 301.25, "sharp_wave", "FP2")]
    assert t["items"][0]["channels"] == ["F7", "T3"]
    assert tracks(tmp_path, "edf/Normal EDF Files/0000013.edf", ["nmt-events"])["tracks"] == []


def test_bids_and_generic_csv(tmp_path):
    edf(tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.edf", 60, 1)
    (tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_events.tsv").write_text(
        "onset\tduration\ttrial_type\n1.5\t2.0\tleft\n5.0\tn/a\tright\n")
    (t,) = tracks(tmp_path, "sub-01/eeg/sub-01_task-rest_eeg.edf", ["bids"])["tracks"]
    assert t["kind"] == "events" and [(i["t0"], i["t1"], i["label"]) for i in t["items"]] == [
        (1.5, 3.5, "left"), (5, 5, "right")]
    edf(tmp_path / "r.edf", 60, 1)
    (tmp_path / "r.annotations.csv").write_text(
        "onset,duration,label,channel,track\n3,2,artifact,,Artifacts\n1,0,spike,F7,Spikes\n2,0,spike,T3,Spikes\n")
    r = tracks(tmp_path, "r.edf", ["csv"])
    by = {t["name"]: t for t in r["tracks"]}
    assert by["Artifacts"]["kind"] == "intervals" and by["Spikes"]["kind"] == "events"
    assert [i["channel"] for i in by["Spikes"]["items"]] == ["F7", "T3"]


def test_hms_votes(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    (tmp_path / "train_eegs").mkdir()
    cols = ["Fp1", "F3", "C3", "P3", "F7", "T3", "T5", "O1", "Fz", "Cz", "Pz", "Fp2", "F4", "C4", "P4", "F8", "T4",
            "T6", "O2", "EKG"]
    data = {c: np.random.default_rng(i).standard_normal(200 * 100).astype(np.float32) for i, c in enumerate(cols)}
    pq.write_table(pa.table(data), tmp_path / "train_eegs" / "1628180742.parquet")
    (tmp_path / "train.csv").write_text(
        "eeg_id,eeg_sub_id,eeg_label_offset_seconds,spectrogram_id,spectrogram_sub_id,spectrogram_label_offset_seconds,"
        "label_id,patient_id,expert_consensus,seizure_vote,lpd_vote,gpd_vote,lrda_vote,grda_vote,other_vote\n"
        "1628180742,0,0.0,353733,0,0.0,127492639,42516,Seizure,3,0,0,0,0,0\n"
        "1628180742,1,6.0,353733,1,6.0,3887563113,42516,LPD,0,5,0,1,0,0\n")
    entry = {"id": "hms", "format": "hms", "root": str(tmp_path), "annotations": ["hms"]}
    s = Service()
    lst, _ = s.handle("recordings", entry, {})
    assert lst["items"][0]["id"] == "train_eegs/1628180742.parquet" and lst["items"][0]["group"] == "42516"
    info, _ = s.handle("recording", entry, {"rec": "train_eegs/1628180742.parquet"})
    assert info["fs"] == 200.0 and info["duration_s"] == 100.0
    assert [c["kind"] for c in info["montages"][0]["channels"]][-1] == "ecg"
    assert next(m for m in info["montages"] if m["id"] == "banana")["available"]
    r, _ = s.handle("annotations", entry, {"rec": "train_eegs/1628180742.parquet"})
    (t,) = r["tracks"]
    assert t["kind"] == "votes" and t["labels"] == ["seizure", "LPD", "GPD", "LRDA", "GRDA", "other"]
    assert [(i["t0"], i["t1"], i["label"], i["votes"]) for i in t["items"]] == [
        (20, 30, "seizure", [3, 0, 0, 0, 0, 0]), (26, 36, "LPD", [0, 5, 0, 1, 0, 0])]


def test_bad_sidecar_becomes_a_note(tmp_path):
    edf(tmp_path / "SN002.edf", 10, 1)
    (tmp_path / "SN002_sleepscoring.txt").write_bytes(b"\xff\xfe\x00garbage")
    r = tracks(tmp_path, "SN002.edf", ["hmc", "nope"])
    assert r["tracks"] == [] and any("nope" in n for n in r["notes"])


def test_synthetic_has_every_kind():
    from eegview.synthetic import ENTRY
    r, _ = Service().handle("annotations", ENTRY, {"rec": "routine_10min"})
    assert {t["kind"] for t in r["tracks"]} == {"intervals", "stages", "events", "votes"}
    for t in r["tracks"]:
        assert [i["t0"] for i in t["items"]] == sorted(i["t0"] for i in t["items"])


@pytest.mark.skipif(not (SAMPLES / "chbmit" / "chb01" / "chb01_03.edf").is_file(), reason="public samples absent")
def test_real_chbmit_sample():
    (t,) = tracks(SAMPLES / "chbmit", "chb01/chb01_03.edf", ["chbmit"])["tracks"]
    assert [(i["t0"], i["t1"]) for i in t["items"]] == [(2996, 3036)]


@pytest.mark.skipif(not (SAMPLES / "siena" / "PN00" / "PN00-1.edf").is_file(), reason="public samples absent")
def test_real_siena_sample():
    (t,) = tracks(SAMPLES / "siena", "PN00/PN00-1.edf", ["siena"])["tracks"]
    assert [(i["t0"], i["t1"]) for i in t["items"]] == [(1143, 1213)]  # 19.58.36 - 19.39.33


@pytest.mark.skipif(not (SAMPLES / "sleep_edf" / "SC4001E0-PSG.edf").is_file(), reason="public samples absent")
def test_real_sleep_edf_sample():
    (t,) = tracks(SAMPLES / "sleep_edf", "SC4001E0-PSG.edf", ["sleep-edf"], exclude=["*Hypnogram*"])["tracks"]
    assert t["kind"] == "stages" and {"W", "N1", "N2", "N3", "R"} <= {i["label"] for i in t["items"]}
    assert t["items"][-1]["t1"] > 7 * 3600
