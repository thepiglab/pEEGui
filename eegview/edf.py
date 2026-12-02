"""EDF / EDF+ / BDF / BDF+ reader (numpy only).

Only the header is parsed up front. Samples are read on demand: a read of samples [a, b) of some signals seeks to
the data records that hold them and reads just those records, so memory follows what is on screen rather than the
size of the file. The source is a path (read with os.pread, so threads can share one open file) or any seekable
binary file object (a zip member held in memory), read under a lock.
"""

from __future__ import annotations

import io
import os
import re
import threading
from dataclasses import dataclass, field

import numpy as np

UV_FACTORS = {"uv": 1.0, "µv": 1.0, "μv": 1.0, "microv": 1.0, "microvolt": 1.0, "microvolts": 1.0,
              "mv": 1e3, "millivolt": 1e3, "v": 1e6, "volt": 1e6, "volts": 1e6, "nv": 1e-3}
BIOPOTENTIAL_KINDS = ("eeg", "eog", "ecg", "emg")
MONTHS = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT",
                                          "NOV", "DEC"])}


def _text(b: bytes) -> str:
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        s = b.decode("latin-1")
    return "".join(" " if (ord(c) < 32 or ord(c) == 127) else c for c in s).strip()


def _number(b: bytes) -> float | None:
    s = _text(b).replace(",", ".")
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if np.isfinite(v) else None


@dataclass
class Signal:
    index: int
    label: str
    transducer: str
    dimension: str
    phys_min: float
    phys_max: float
    dig_min: float
    dig_max: float
    prefilter: str
    samples_per_record: int
    offset: int = 0  # byte offset of this signal inside a data record
    annotation: bool = False
    fs: float = 0.0
    gain: float = 1.0  # physical = digital * gain + bias
    bias: float = 0.0


@dataclass
class Annotation:
    onset: float  # seconds after the start of the first data record
    duration: float
    text: str
    channel: str | None = None


@dataclass
class EdfHeader:
    version: str
    patient: str
    recording: str
    start: str | None  # ISO date-time, or None when the header's date or time cannot be read
    header_bytes: int
    reserved: str
    n_records_header: int
    record_duration: float
    signals: list = field(default_factory=list)
    bdf: bool = False
    plus: bool = False
    discontinuous: bool = False
    notes: list = field(default_factory=list)


def _start_iso(date: str, time: str, recording: str, plus: bool = False) -> str | None:
    if plus and re.match(r"\s*startdate\s+x\b", recording, re.IGNORECASE):  # EDF+: the start date is not known
        return None
    d = re.findall(r"\d+", date)
    t = re.findall(r"\d+", time)
    if len(d) != 3 or len(t) != 3:
        return None
    day, month, yy = (int(x) for x in d)
    year = 1900 + yy if yy >= 85 else 2000 + yy
    m = re.match(r"\s*startdate\s+(\d{1,2})-([A-Za-z]{3})-(\d{4})", recording, re.IGNORECASE)
    if m and m.group(2).upper() in MONTHS:  # EDF+ four-digit year takes precedence
        day, month, year = int(m.group(1)), MONTHS[m.group(2).upper()], int(m.group(3))
    hh, mm, ss = (int(x) for x in t)
    if not (1 <= month <= 12 and 1 <= day <= 31 and hh < 24 and mm < 60 and ss < 61):
        return None
    return f"{year:04d}-{month:02d}-{day:02d}T{hh:02d}:{mm:02d}:{ss:02d}"


def parse_header(raw: bytes, file_size: int) -> tuple[EdfHeader, int, int]:
    """Header, the number of data records actually present, and the bytes per record."""
    if len(raw) < 256:
        raise ValueError("not an EDF/BDF file: shorter than its 256-byte header")
    bdf = raw[0] == 0xFF
    version = "BDF" if bdf else _text(raw[0:8])
    if not bdf and version not in ("0", ""):
        raise ValueError(f"not an EDF/BDF file (version field {version!r})")
    patient, recording = _text(raw[8:88]), _text(raw[88:168])
    date, time = _text(raw[168:176]), _text(raw[176:184])
    hb = _number(raw[184:192])
    reserved = _text(raw[192:236])
    nrec = _number(raw[236:244])
    dur = _number(raw[244:252])
    ns = _number(raw[252:256])
    if ns is None or ns < 0 or ns != int(ns):
        raise ValueError("EDF header: bad number of signals")
    ns = int(ns)
    plus = reserved.upper().startswith(("EDF+", "BDF+"))
    hdr = EdfHeader(version=version, patient=patient, recording=recording,
                    start=_start_iso(date, time, recording, plus),
                    header_bytes=int(hb) if hb else 256 * (ns + 1), reserved=reserved,
                    n_records_header=int(nrec) if nrec is not None else -1,
                    record_duration=float(dur) if dur is not None else 0.0, bdf=bdf)
    up = reserved.upper()
    hdr.plus = up.startswith("EDF+") or up.startswith("BDF+")
    hdr.discontinuous = up.startswith("EDF+D") or up.startswith("BDF+D")
    if hdr.header_bytes != 256 * (ns + 1):
        hdr.notes.append(f"header size field says {hdr.header_bytes} bytes, expected {256 * (ns + 1)}")
        hdr.header_bytes = 256 * (ns + 1)
    if len(raw) < hdr.header_bytes:
        raise ValueError("EDF header is truncated")

    def fields(start: int, width: int) -> list:
        return [raw[start + i * width: start + (i + 1) * width] for i in range(ns)]

    o = 256
    cols = {}
    for name, width in (("label", 16), ("transducer", 80), ("dimension", 8), ("pmin", 8), ("pmax", 8),
                        ("dmin", 8), ("dmax", 8), ("prefilter", 80), ("spr", 8), ("reserved", 32)):
        cols[name] = fields(o, width)
        o += width * ns
    bps = 3 if bdf else 2
    offset = 0
    for i in range(ns):
        label = _text(cols["label"][i])
        spr = _number(cols["spr"][i])
        spr = int(spr) if spr and spr > 0 else 0
        pmin, pmax = _number(cols["pmin"][i]), _number(cols["pmax"][i])
        dmin, dmax = _number(cols["dmin"][i]), _number(cols["dmax"][i])
        s = Signal(index=i, label=label, transducer=_text(cols["transducer"][i]),
                   dimension=_text(cols["dimension"][i]), phys_min=pmin if pmin is not None else -1.0,
                   phys_max=pmax if pmax is not None else 1.0, dig_min=dmin if dmin is not None else -32768.0,
                   dig_max=dmax if dmax is not None else 32767.0, prefilter=_text(cols["prefilter"][i]),
                   samples_per_record=spr, offset=offset)
        s.annotation = label in ("EDF Annotations", "BDF Annotations")
        if s.dig_max != s.dig_min:
            # phys_max < phys_min is allowed (inverted polarity); the negative gain undoes it.
            s.gain = (s.phys_max - s.phys_min) / (s.dig_max - s.dig_min)
            s.bias = s.phys_min - s.dig_min * s.gain
        elif not s.annotation:
            hdr.notes.append(f"signal {label!r}: digital min equals max; raw digital values shown")
        s.fs = spr / hdr.record_duration if hdr.record_duration > 0 else 0.0
        offset += spr * bps
        hdr.signals.append(s)
    record_bytes = offset
    present = (file_size - hdr.header_bytes) // record_bytes if record_bytes > 0 else 0
    present = max(0, present)
    n = hdr.n_records_header
    if n < 0:
        hdr.notes.append(f"header does not state the number of data records; {present} found in the file")
        n = present
    elif present < n:
        hdr.notes.append(f"file is truncated: header says {n} data records, {present} are present")
        n = present
    if hdr.discontinuous:
        hdr.notes.append("EDF+D (discontinuous): data records are shown back to back; gaps between them are "
                         "not drawn")
    return hdr, n, record_bytes


def parse_tals(data: bytes, first_in_record: bool) -> tuple[float | None, list]:
    """Time-stamped annotation lists of one annotation signal in one record: (record start, [(onset, duration,
    text)]). A TAL is +onset[\\x15duration]\\x14text\\x14...\\x14\\x00; the record's first TAL keeps time (empty
    first text)."""
    out = []
    start = None
    first = first_in_record
    for tal in data.split(b"\x00"):
        if not tal:
            continue
        parts = tal.split(b"\x14")
        head = parts[0]
        if b"\x15" in head:
            on_b, du_b = head.split(b"\x15", 1)
        else:
            on_b, du_b = head, None
        try:
            onset = float(on_b.decode("latin-1").strip())
        except ValueError:
            continue
        duration = 0.0
        if du_b:
            try:
                duration = max(0.0, float(du_b.decode("latin-1").strip()))
            except ValueError:
                duration = 0.0
        texts = parts[1:]
        if first:
            first = False
            start = onset
            if texts and not texts[0]:
                texts = texts[1:]
        for t in texts:
            try:
                s = t.decode("utf-8")
            except UnicodeDecodeError:
                s = t.decode("latin-1")
            s = s.strip()
            if s:
                out.append((onset, duration, s))
    return start, out


class EdfFile:
    """One EDF/BDF file. `source` is a path or a seekable binary file object."""

    def __init__(self, source):
        self._lock = threading.Lock()
        self._ann_lock = threading.Lock()
        self._fd = None
        self._fobj = None
        if isinstance(source, (str, os.PathLike)):
            self.path = os.fspath(source)
            self._fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            size = os.fstat(self._fd).st_size
        else:
            self.path = getattr(source, "name", None)
            self._fobj = source
            source.seek(0, io.SEEK_END)
            size = source.tell()
        head = self._pread(0, 256)
        ns = _number(head[252:256]) if len(head) >= 256 else None
        if ns is None:
            self.close()
            raise ValueError("not an EDF/BDF file")
        raw = self._pread(0, 256 * (int(ns) + 1))
        try:
            self.header, self.n_records, self.record_bytes = parse_header(raw, size)
        except Exception:
            self.close()
            raise
        self.signals = self.header.signals
        self.bps = 3 if self.header.bdf else 2
        self._ann_cache = None
        self._record_starts = None

    # -- low-level reads --
    def _pread(self, offset: int, n: int) -> bytes:
        if self._fd is not None and hasattr(os, "pread"):
            chunks, got = [], 0
            while got < n:
                b = os.pread(self._fd, n - got, offset + got)
                if not b:
                    break
                chunks.append(b)
                got += len(b)
            return b"".join(chunks)
        with self._lock:
            if self._fd is not None:
                os.lseek(self._fd, offset, os.SEEK_SET)
                return os.read(self._fd, n)
            self._fobj.seek(offset)
            return self._fobj.read(n)

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def __del__(self):
        self.close()

    # -- properties --
    @property
    def duration_s(self) -> float:
        return self.n_records * self.header.record_duration

    @property
    def data_signals(self) -> list:
        return [s for s in self.signals if not s.annotation and s.samples_per_record > 0]

    @property
    def format_name(self) -> str:
        base = "BDF" if self.header.bdf else "EDF"
        if self.header.plus:
            return base + ("+D" if self.header.discontinuous else "+C")
        return base

    def _records(self, r0: int, r1: int) -> np.ndarray:
        """Records [r0, r1) as a uint8 array [r1 - r0, record_bytes]."""
        r0, r1 = max(0, r0), min(self.n_records, r1)
        if r1 <= r0 or self.record_bytes == 0:
            return np.zeros((0, self.record_bytes), np.uint8)
        off = self.header.header_bytes + r0 * self.record_bytes
        buf = self._pread(off, (r1 - r0) * self.record_bytes)
        n = len(buf) // self.record_bytes
        return np.frombuffer(buf, np.uint8, n * self.record_bytes).reshape(n, self.record_bytes)

    def _decode(self, block: np.ndarray, sig: Signal) -> np.ndarray:
        """Digital samples of one signal from a block of records, as int32 [n_records * spr]."""
        nb = sig.samples_per_record * self.bps
        part = np.ascontiguousarray(block[:, sig.offset: sig.offset + nb])
        if self.bps == 2:
            return part.view("<i2").reshape(-1).astype(np.int32)
        b = part.reshape(-1, 3)
        return (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].view(np.int8).astype(np.int32) << 16))

    def read_digital(self, sig_index: int, a: int, b: int) -> np.ndarray:
        sig = self.signals[sig_index]
        spr = sig.samples_per_record
        n_total = self.n_records * spr
        a, b = max(0, a), min(n_total, b)
        if b <= a:
            return np.zeros(0, np.int32)
        r0, r1 = a // spr, -(-b // spr)
        d = self._decode(self._records(r0, r1), sig)
        return d[a - r0 * spr: b - r0 * spr]

    def read_physical(self, sig_indices, a_by_sig, b_by_sig, scale=None) -> list:
        """Physical samples [a, b) (each signal's own grid) of several signals with one read of the records they
        span. `scale[i]` multiplies signal i (unit conversion). Samples the file lacks are NaN."""
        spans = []
        r0, r1 = None, None
        for i, a, b in zip(sig_indices, a_by_sig, b_by_sig):
            spr = self.signals[i].samples_per_record
            lo, hi = a // spr, -(-b // spr)
            r0 = lo if r0 is None else min(r0, lo)
            r1 = hi if r1 is None else max(r1, hi)
            spans.append((i, a, b))
        if r0 is None:
            return []
        rr0, rr1 = max(0, r0), max(0, min(self.n_records, r1))
        block = self._records(rr0, rr1)
        got = block.shape[0]
        out = []
        for k, (i, a, b) in enumerate(spans):
            sig = self.signals[i]
            spr = sig.samples_per_record
            res = np.full(b - a, np.nan, np.float32)
            if got:
                d = self._decode(block, sig)
                first = rr0 * spr  # sample index of d[0]
                lo, hi = max(a, first), min(b, first + d.shape[0])
                if hi > lo:
                    g = sig.gain * (scale[k] if scale is not None else 1.0)
                    o = sig.bias * (scale[k] if scale is not None else 1.0)
                    res[lo - a: hi - a] = d[lo - first: hi - first].astype(np.float32) * np.float32(g) + np.float32(o)
            out.append(res)
        return out

    # -- annotations --
    def _scan_annotations(self) -> None:
        sigs = [s for s in self.signals if s.annotation]
        anns, starts = [], []
        if sigs and self.n_records > 0:
            # Read only the annotation bytes of each record (a few hundred bytes), in blocks of records when they
            # make up much of a record.
            lo = min(s.offset for s in sigs)
            hi = max(s.offset + s.samples_per_record * self.bps for s in sigs)
            per_record = hi - lo
            batch = max(1, min(self.n_records, (8 << 20) // max(1, self.record_bytes)))
            r = 0
            while r < self.n_records:
                if per_record * 4 >= self.record_bytes:
                    block = self._records(r, r + batch)
                    rows = [bytes(block[j, lo:hi]) for j in range(block.shape[0])]
                    step = block.shape[0]
                else:
                    rows = []
                    for j in range(r, min(self.n_records, r + 4096)):
                        rows.append(self._pread(self.header.header_bytes + j * self.record_bytes + lo, per_record))
                    step = len(rows)
                if step == 0:
                    break
                for j, row in enumerate(rows):
                    rec_start = None
                    for k, s in enumerate(sigs):
                        o = s.offset - lo
                        start, items = parse_tals(row[o: o + s.samples_per_record * self.bps], k == 0)
                        if k == 0:
                            rec_start = start
                        anns.extend(items)
                    starts.append(rec_start)
                r += step
        self._record_starts = starts
        first = next((s for s in starts if s is not None), 0.0) if starts else 0.0
        dur = self.header.record_duration
        disc = self.header.discontinuous and starts and all(s is not None for s in starts)
        out = []
        seen = set()
        for onset, duration, text in anns:
            if disc:
                # place the onset in the record that holds it, records drawn back to back
                k = int(np.searchsorted(np.asarray(starts, float), onset, side="right")) - 1
                k = max(0, k)
                t = k * dur + (onset - starts[k])
            else:
                t = onset - first
            channel = None
            if "@@" in text:
                text, channel = (p.strip() for p in text.split("@@", 1))
            key = (round(t, 6), round(duration, 6), text, channel)
            if key in seen:  # the same TAL repeated in consecutive records
                continue
            seen.add(key)
            out.append(Annotation(t, duration, text, channel or None))
        out.sort(key=lambda a: a.onset)
        self._ann_cache = out

    def annotations(self) -> list:
        with self._ann_lock:
            if self._ann_cache is None:
                self._scan_annotations()
        return self._ann_cache

    @property
    def has_annotation_signal(self) -> bool:
        return any(s.annotation for s in self.signals)


def uv_factor(dimension: str) -> float | None:
    """Factor from the file's physical dimension to microvolts, or None for a non-voltage unit."""
    d = dimension.strip().lower().replace(" ", "")
    if d in UV_FACTORS:
        return UV_FACTORS[d]
    return None
