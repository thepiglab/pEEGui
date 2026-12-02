"""Tiles (API.md /api/tile): level L has bins of 2^L samples; tile I of level L covers samples
[I * bins * 2^L, (I + 1) * bins * 2^L). Read the span plus filter padding, apply the montage, filter (zero phase),
drop the padding, reduce to bins (one sample per bin at level 0, (min, max) above)."""

from __future__ import annotations

import json
import struct
import zlib

import numpy as np

from . import dsp
from .montage import Montage, apply

TILE_BINS = 1024
# Samples per channel held at once while computing a tile; bounded by C_in x block <= READ_BUDGET floats.
READ_BUDGET = 1 << 23


def max_level(n_samples: int, bins: int = TILE_BINS) -> int:
    """Smallest level at which one tile covers the whole recording."""
    level = 0
    while bins * (1 << level) < n_samples:
        level += 1
    return level


def tile_span(level: int, index: int, bins: int = TILE_BINS) -> tuple[int, int]:
    f = 1 << level
    return index * bins * f, (index + 1) * bins * f


def block_size(n_inputs: int, level: int) -> int:
    b = READ_BUDGET // max(1, n_inputs)
    b = 1 << max(16, min(20, b.bit_length() - 1))
    return max(b, 1 << level)


def compute(rec, montage: Montage, level: int, index: int, hp: float = 0.0, lp: float = 0.0, notch: float = 0.0,
            bins: int = TILE_BINS) -> tuple[dict, np.ndarray]:
    """(header, float32 data) of one tile: data [C, bins] at level 0, [C, bins, 2] above."""
    f = 1 << level
    s0, s1 = tile_span(level, index, bins)
    n = rec.n_samples
    c = len(montage.channels)
    out = np.full((c, bins) if level == 0 else (c, bins, 2), np.nan, np.float32)
    e = min(s1, n)
    inputs = montage.inputs
    m = montage.matrix[:, inputs]
    if e > s0 and c:
        def read(lo, hi):
            return apply(m, rec.read_samples(lo, hi, inputs))
        for s, y in dsp.filter_blocks(read, s0, e, n, rec.fs, hp, lp, notch, block_size(len(inputs), level)):
            b0 = (s - s0) // f
            if level == 0:
                out[:, b0: b0 + y.shape[1]] = y
            else:
                r = dsp.minmax_bins(y, f)
                out[:, b0: b0 + r.shape[1]] = r
    valid = 0 if e <= s0 else min(bins, -(-(e - s0) // f))
    header = {"level": level, "index": index, "t0": s0 / rec.fs, "dt": f / rec.fs, "bins": bins, "channels": c,
              "minmax": level > 0, "valid_bins": valid}
    return header, out


def encode(header: dict, data: np.ndarray) -> bytes:
    """uint32 LE header length, JSON header, zero padding to a multiple of 4, float32 LE body."""
    j = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-(4 + len(j))) % 4
    return struct.pack("<I", len(j)) + j + b"\x00" * pad + np.ascontiguousarray(data, "<f4").tobytes()


def decode(buf: bytes) -> tuple[dict, np.ndarray]:
    """Inverse of encode (for tests and clients)."""
    (n,) = struct.unpack_from("<I", buf, 0)
    header = json.loads(buf[4: 4 + n].decode("utf-8"))
    off = 4 + n + ((-(4 + n)) % 4)
    data = np.frombuffer(buf, "<f4", offset=off)
    shape = (header["channels"], header["bins"]) + ((2,) if header["minmax"] else ())
    return header, data.reshape(shape)


WIRE = "f16z"  # tile bodies between a remote worker and the local server: float16, deflated
F16_MAX = 65000.0


def pack_wire(body: bytes) -> bytes:
    """A tile as encode() made it, with the float32 values as deflated float16: about a third of the bytes over a
    slow link. float16 keeps 11 significant bits (0.05 % of the value), far below a display pixel; values beyond
    its range are clipped, NaN gaps are kept."""
    header, data = decode(body)
    small = np.clip(data, -F16_MAX, F16_MAX).astype("<f2")
    return zlib.compress(small.tobytes(), 1)


def unpack_wire(header: dict, payload: bytes) -> bytes:
    """Inverse of pack_wire: the full tile bytes of the HTTP API."""
    shape = (header["channels"], header["bins"]) + ((2,) if header["minmax"] else ())
    data = np.frombuffer(zlib.decompress(payload), "<f2").reshape(shape).astype("<f4")
    return encode({k: v for k, v in header.items() if k != "wire"}, data)
