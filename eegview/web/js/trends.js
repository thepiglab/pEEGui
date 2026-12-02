// The trend strip's data: which epoch length, chunked fetching outward from the view, a per-recording cache, and
// the pure pieces the strip is drawn from (per-frequency median normalisation, percentile ranges, viridis,
// the hover readout). Drawing is in plot.js (drawTrends); see API.md for /api/trends.

export const EPOCH_STEPS = [2, 5, 10, 20, 30, 60, 120, 300, 600];
export const MAX_EPOCHS_SHOWN = 480;
export const CHUNK_EPOCHS = 60;
export const MAX_IN_FLIGHT = 2;
export const FADE_MS = 150;
/** Spectrogram colour: log power relative to the frequency's own median, clipped to ±SPEC_DB dB. */
export const SPEC_DB = 10;
/** Asymmetry bars are clipped to ±ASYM_CLIP. */
export const ASYM_CLIP = 0.5;

/**
 * Strip rows, top to bottom. code: the letter kept in the URL hash. h: height in CSS px. def: on by default.
 * Asymmetry is drawn as (L − R) / (L + R) of alpha/delta: bars below the zero line (blue) mean the left side's
 * alpha/delta is lower, bars above it (red) the right side's.
 */
export const TREND_ROWS = [
  { id: 'specL', code: 'l', label: 'Spectrum L', name: 'Spectrogram, left', h: 30, def: true,
    tip: 'Spectrogram of the left hemisphere, 1–30 Hz (low at the bottom); colour is power relative to each frequency’s median over the recording, ±10 dB' },
  { id: 'specR', code: 'r', label: 'Spectrum R', name: 'Spectrogram, right', h: 30, def: true,
    tip: 'Spectrogram of the right hemisphere, 1–30 Hz (low at the bottom); colour is power relative to each frequency’s median over the recording, ±10 dB' },
  { id: 'adr', code: 'a', label: 'Alpha/delta', name: 'Alpha/delta', h: 34, def: true,
    tip: 'Alpha/delta power ratio, left (blue) and right (red), on a log axis; lower means more slowing' },
  { id: 'asym', code: 's', label: 'Asymmetry', name: 'Asymmetry', h: 22, def: true,
    tip: 'Asymmetry of alpha/delta, (L − R) / (L + R), clipped to ±0.5: bars below the line (blue) mean the left is lower, above it (red) the right is lower' },
  { id: 'supp', code: 'p', label: 'Suppression', name: 'Suppression', h: 16, def: false,
    tip: 'Suppression: share of 0.5 s windows under 10 µV peak-to-peak, 0 to 1' },
  { id: 'sef', code: 'e', label: 'Spectral edge', name: 'Spectral edge', h: 30, def: false,
    tip: '95 % spectral edge frequency of 1–30 Hz, left (blue) and right (red)' },
];
const BY_ID = new Map(TREND_ROWS.map((r) => [r.id, r]));
export const trendRow = (id) => BY_ID.get(id);

// ---------------------------------------------------------------------------
// Choice of rows, kept in the URL hash as one key: `tr=<letters>` (strip on) or `tr=-<letters>` (strip off,
// rows remembered). null = untouched: the defaults apply.

export function trendChoice(tr) {
  if (tr == null || !/^-?[a-z]*$/.test(tr)) return { on: true, rows: new Set(TREND_ROWS.filter((r) => r.def).map((r) => r.id)), set: false };
  const off = tr.startsWith('-');
  const rows = new Set(TREND_ROWS.filter((r) => tr.includes(r.code)).map((r) => r.id));
  return { on: !off && rows.size > 0, rows, set: true };
}
export function encodeTrendChoice(on, rows) {
  const codes = TREND_ROWS.filter((r) => rows.has(r.id)).map((r) => r.code).join('');
  return (on ? '' : '-') + codes;
}

// ---------------------------------------------------------------------------
// Epochs and chunks

/** The smallest epoch length (s) that covers the recording in at most `max` epochs. */
export function chooseEpoch(duration, max = MAX_EPOCHS_SHOWN) {
  for (const e of EPOCH_STEPS) if (Math.ceil(duration / e) <= max) return e;
  return EPOCH_STEPS[EPOCH_STEPS.length - 1];
}

/** Number of epochs as the service counts them: ceil(samples / round(epoch * fs)). */
export function epochCount(duration, fs, epoch) {
  if (!(fs > 0)) return Math.max(1, Math.ceil(duration / epoch));
  const el = Math.max(1, Math.round(epoch * fs));
  return Math.max(1, Math.ceil(Math.round(duration * fs) / el));
}

/**
 * Epochs per request: at most CHUNK_EPOCHS, and few enough that one request reads well under the service's 2^26
 * sample values (recorded channels x epoch samples). At least 1.
 */
export function chunkSize(nChannels, epoch, fs, max = CHUNK_EPOCHS) {
  if (!(nChannels > 0) || !(fs > 0)) return max;
  return Math.max(1, Math.min(max, Math.floor(4e7 / (nChannels * epoch * fs))));
}

/** Chunks [e0, e1) of at most `size` epochs covering n epochs. */
export function makeChunks(n, size = CHUNK_EPOCHS) {
  const out = [];
  for (let e0 = 0; e0 < n; e0 += size) out.push({ e0, e1: Math.min(n, e0 + size), state: 'none', at: 0 });
  return out;
}

/** Chunk indices outward from `centre`: c, c+1, c-1, c+2, c-2, … */
export function chunkOrder(nChunks, centre) {
  if (nChunks <= 0) return [];
  const c = Math.min(nChunks - 1, Math.max(0, Math.floor(centre)));
  const out = [c];
  for (let d = 1; out.length < nChunks; d++) {
    if (c + d < nChunks) out.push(c + d);
    if (c - d >= 0) out.push(c - d);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Pure numerics

function median(sorted) {
  const n = sorted.length;
  if (!n) return NaN;
  return n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
}

/**
 * Per-frequency median of positive finite values over epochs. spec: Float32Array of n * F (epoch-major), NaN
 * where missing. Returns Float32Array(F) (NaN for a frequency with no values).
 */
export function freqMedians(spec, n, F) {
  const out = new Float32Array(F);
  const col = [];
  for (let f = 0; f < F; f++) {
    col.length = 0;
    for (let e = 0; e < n; e++) { const v = spec[e * F + f]; if (v > 0) col.push(v); }
    col.sort((a, b) => a - b);
    out[f] = median(col);
  }
  return out;
}

/** dB of p relative to m: 10 log10(p / m); NaN when either is not positive. */
export const relDb = (p, m) => (p > 0 && m > 0 ? 10 * Math.log10(p / m) : NaN);

/**
 * [lo, hi] of the finite values at the given quantiles (linear interpolation), or null. With log, only positive
 * values count. A degenerate range is widened a little so it can be drawn.
 */
export function percentileRange(values, qlo = 0.02, qhi = 0.98, { log = false } = {}) {
  const a = [];
  for (const arr of Array.isArray(values) && values.length && typeof values[0] !== 'number' ? values : [values]) {
    for (let i = 0; i < arr.length; i++) { const v = arr[i]; if (v === v && v != null && (!log || v > 0)) a.push(v); }
  }
  if (!a.length) return null;
  a.sort((x, y) => x - y);
  const q = (p) => { const k = p * (a.length - 1), i = Math.floor(k), f = k - i; return i + 1 < a.length ? a[i] + f * (a[i + 1] - a[i]) : a[i]; };
  let lo = q(qlo), hi = q(qhi);
  if (!(hi > lo)) {
    if (log) { lo /= 1.25; hi *= 1.25; } else { const d = Math.abs(lo) * 0.1 || 1; lo -= d; hi += d; }
  }
  return [lo, hi];
}

// Viridis, as a 256-entry lookup from a polynomial fit (Matt Zucker's, CC0).
const VC = [
  [0.2777273272234177, 0.005407344544966578, 0.3340998053353061], [0.1050930431085774, 1.404613529898575, 1.384590162594685],
  [-0.3308618287255563, 0.214847559468213, 0.09509516302823659], [-4.634230498983486, -5.799100973351585, -19.33244095627987],
  [6.228269936347081, 14.17993336680509, 56.69055260068105], [4.776384997670288, -13.74514537774601, -65.35303263337234],
  [-5.435455855934631, 4.645852612178535, 26.3124352495832],
];
export const VIRIDIS = (() => {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    for (let c = 0; c < 3; c++) {
      let v = VC[6][c];
      for (let k = 5; k >= 0; k--) v = v * t + VC[k][c];
      lut[i * 3 + c] = Math.round(Math.min(1, Math.max(0, v)) * 255);
    }
  }
  return lut;
})();
export function viridis(t) {
  const i = Math.round(Math.min(1, Math.max(0, t)) * 255) * 3;
  return [VIRIDIS[i], VIRIDIS[i + 1], VIRIDIS[i + 2]];
}

// ---------------------------------------------------------------------------
// Formatting for the strip and the hover chip

/** Two significant figures, minus sign as U+2212. */
export function fmtTrend(x) {
  if (x == null || x !== x) return '–';
  const a = Math.abs(x);
  const s = a >= 100 ? x.toFixed(0) : a >= 10 ? x.toFixed(1) : a >= 1 ? x.toFixed(1) : a > 0 ? x.toPrecision(2) : '0';
  return s.replace('-', '−');
}
const signed = (x, d = 2) => (x == null || x !== x ? '–' : (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(d));

/**
 * Hover readout parts for epoch e of a trend set: ADR left/right, asymmetry, then the hovered row's own value
 * (fy: 0 bottom .. 1 top within that row, for the spectrogram's frequency).
 */
export function trendReadout(set, e, rowId, fy = 0.5) {
  if (!set || e < 0 || e >= set.n || !set.loaded[e]) return [];
  const s = set.series;
  const parts = [`α/δ L ${fmtTrend(s.adrL[e])} R ${fmtTrend(s.adrR[e])}`, `asym ${signed(s.ai[e])}`];
  if ((rowId === 'specL' || rowId === 'specR') && set.F) {
    const side = rowId === 'specL' ? 'L' : 'R';
    const F = set.F, fr = set.freqs;
    const f = Math.min(F - 1, Math.max(0, Math.round(fy * (F - 1))));
    const spec = side === 'L' ? set.specL : set.specR, med = side === 'L' ? set.medL : set.medR;
    const db = spec && med ? relDb(spec[e * F + f], med[f]) : NaN;
    parts.push(`${side} ${+fr[f].toFixed(1)} Hz ${db === db ? signed(db, 1) + ' dB' : '–'}`);
  } else if (rowId === 'supp') parts.push(`supp ${s.supp[e] === s.supp[e] ? Math.round(s.supp[e] * 100) + ' %' : '–'}`);
  else if (rowId === 'sef') parts.push(`SEF95 L ${fmtTrend(s.sefL[e])} R ${fmtTrend(s.sefR[e])} Hz`);
  return parts;
}

// ---------------------------------------------------------------------------
// One recording's trends at one epoch length

const SERIES = { adrL: ['adr', 'L'], adrR: ['adr', 'R'], ai: ['ai_adr'], supp: ['suppression'], sefL: ['sef95', 'L'], sefR: ['sef95', 'R'] };

export class TrendSet {
  constructor(key, epoch, n, chunkSize = CHUNK_EPOCHS) {
    this.key = key;
    this.epoch = epoch;
    this.n = n;
    this.chunkSize = chunkSize;
    this.chunks = makeChunks(n, chunkSize);
    this.loaded = new Uint8Array(n);
    this.series = {};
    for (const k of Object.keys(SERIES)) this.series[k] = new Float32Array(n).fill(NaN);
    this.F = 0; this.freqs = null; this.specL = null; this.specR = null; this.medL = null; this.medR = null;
    this.ranges = { adr: null, sef: null };
    this.version = 0;
    this.error = null;          // Error of the last failed chunk (the strip offers Retry)
    this.unavailable = null;    // sentence from the service when it has no trends for this recording
    this.images = null;         // {L, R} canvases of n x F, painted by paintSpec
    this.imagesVersion = -1;
  }

  /** Rebuild chunks at a smaller size (the service allows fewer epochs per request); loaded ones stay. */
  rechunk(size) {
    this.chunkSize = size;
    this.chunks = makeChunks(this.n, size).map((c) => {
      let all = true;
      for (let e = c.e0; e < c.e1; e++) if (!this.loaded[e]) { all = false; break; }
      return all ? { ...c, state: 'ok', at: 0 } : c;
    });
  }

  /** Put one reply into the arrays. */
  apply(r, now = 0) {
    const e0 = r.e0, e1 = r.e1;
    const get = (path) => path.reduce((o, k) => (o == null ? null : o[k]), r);
    for (const [k, path] of Object.entries(SERIES)) {
      const src = get(path) || [];
      const dst = this.series[k];
      for (let i = 0; i < e1 - e0; i++) { const v = src[i]; dst[e0 + i] = v == null ? NaN : v; }
    }
    const spec = r.spec;
    if (spec && spec.freqs && spec.freqs.length) {
      if (!this.F) {
        this.F = spec.freqs.length;
        this.freqs = Float32Array.from(spec.freqs);
        this.specL = new Float32Array(this.n * this.F).fill(NaN);
        this.specR = new Float32Array(this.n * this.F).fill(NaN);
      }
      const F = this.F;
      for (const [side, dst] of [['L', this.specL], ['R', this.specR]]) {
        const rows = spec[side] || [];
        for (let i = 0; i < e1 - e0; i++) {
          const row = rows[i];
          const o = (e0 + i) * F;
          for (let f = 0; f < F; f++) { const v = row ? row[f] : null; dst[o + f] = v == null ? NaN : v; }
        }
      }
    }
    for (let e = e0; e < e1; e++) this.loaded[e] = 1;
    for (const c of this.chunks) if (c.e0 >= e0 && c.e1 <= e1) { c.state = 'ok'; c.at = now; }
    this.recompute();
  }

  recompute() {
    if (this.F) {
      this.medL = freqMedians(this.specL, this.n, this.F);
      this.medR = freqMedians(this.specR, this.n, this.F);
    }
    this.ranges.adr = percentileRange([this.series.adrL, this.series.adrR], 0.02, 0.98, { log: true });
    this.ranges.sef = percentileRange([this.series.sefL, this.series.sefR], 0.02, 0.98);
    this.version++;
  }

  /** 0..1 fade of chunk c at time now (1 when it arrived FADE_MS ago or earlier). */
  fade(c, now) { return c.state !== 'ok' ? 0 : c.at ? Math.min(1, Math.max(0, (now - c.at) / FADE_MS)) : 1; }
  get complete() { return this.chunks.every((c) => c.state === 'ok'); }
}

/**
 * Paint a set's spectrograms into two n x F canvases (row 0 = highest frequency): viridis of the dB relative to
 * each frequency's median, clipped to ±SPEC_DB; missing epochs transparent. Called when chunks arrive, never per
 * frame. makeCanvas(w, h) returns a 2-D canvas (a DOM or offscreen canvas).
 */
export function paintSpec(set, makeCanvas) {
  if (!set.F || set.imagesVersion === set.version) return set.images;
  const n = set.n, F = set.F;
  if (!set.images) set.images = { L: makeCanvas(n, F), R: makeCanvas(n, F) };
  for (const side of ['L', 'R']) {
    const cv = set.images[side];
    const cx = cv.getContext('2d');
    const img = cx.createImageData(n, F);
    const d = img.data;
    const spec = side === 'L' ? set.specL : set.specR, med = side === 'L' ? set.medL : set.medR;
    for (let e = 0; e < n; e++) {
      for (let f = 0; f < F; f++) {
        const db = relDb(spec[e * F + f], med[f]);
        if (db !== db) continue;
        const k = Math.round(Math.min(1, Math.max(0, (db + SPEC_DB) / (2 * SPEC_DB))) * 255) * 3;
        const o = ((F - 1 - f) * n + e) * 4;
        d[o] = VIRIDIS[k]; d[o + 1] = VIRIDIS[k + 1]; d[o + 2] = VIRIDIS[k + 2]; d[o + 3] = 255;
      }
    }
    cx.putImageData(img, 0, 0);
  }
  set.imagesVersion = set.version;
  return set.images;
}

// ---------------------------------------------------------------------------
// Fetching: one current recording; chunks nearest the view first, at most MAX_IN_FLIGHT requests.

export class TrendStore {
  /** fetch(p, signal) -> Promise of the /api/trends reply, p = {ds, rec, epoch, e0, e1}. onUpdate() redraws. */
  constructor({ fetch, onUpdate = () => {}, now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now()) }) {
    this.fetch = fetch;
    this.onUpdate = onUpdate;
    this.now = now;
    this.sets = new Map();
    this.cur = null;
    this.params = null;
    this.active = new Set();   // {ctl, chunk}
    this.tCentre = 0;          // the view's centre (s): the chunk nearest it is fetched first
  }

  /**
   * Make (ds, rec) current; anything in flight for another recording is cancelled. nChannels: the recorded
   * channels, for the chunk size; tCentre: the view's centre (s). Returns the set.
   */
  open(ds, rec, duration, fs, nChannels = 0, tCentre = this.tCentre) {
    this.tCentre = tCentre;
    const epoch = chooseEpoch(duration);
    const key = `${ds}|${rec}|${epoch}`;
    if (this.cur && this.cur.key === key) return this.cur;
    this.cancel();
    let set = this.sets.get(key);
    if (!set) {
      set = new TrendSet(key, epoch, epochCount(duration, fs, epoch), chunkSize(nChannels, epoch, fs));
      this.sets.set(key, set);
    }
    this.cur = set;
    this.params = { ds, rec, epoch };
    this.pump();
    return set;
  }

  /** Abort everything in flight (another recording opened, or the strip was hidden). */
  cancel() {
    for (const a of this.active) { a.ctl.abort(); if (a.chunk.state === 'loading') a.chunk.state = 'none'; }
    this.active.clear();
  }

  close() { this.cancel(); this.cur = null; this.params = null; }

  /** The view's centre, in seconds: the next chunk fetched is the one nearest it. */
  setView(tCentre) {
    this.tCentre = tCentre;
    if (this.cur) this.pump();
  }

  retry() {
    const set = this.cur;
    if (!set) return;
    set.error = null;
    for (const c of set.chunks) if (c.state === 'error') c.state = 'none';
    this.pump();
    this.onUpdate();
  }

  get busy() { return this.active.size > 0; }

  pump() {
    const set = this.cur;
    if (!set || set.error || set.unavailable) return;
    while (this.active.size < MAX_IN_FLIGHT) {
      const c0 = Math.floor(this.tCentre / set.epoch / set.chunkSize);
      const next = chunkOrder(set.chunks.length, c0).map((i) => set.chunks[i]).find((c) => c.state === 'none');
      if (!next) return;
      this.start(set, next);
    }
  }

  start(set, chunk) {
    const ctl = new AbortController();
    const a = { ctl, chunk };
    chunk.state = 'loading';
    this.active.add(a);
    const p = { ...this.params, e0: chunk.e0, e1: chunk.e1 };
    Promise.resolve().then(() => this.fetch(p, ctl.signal)).then((r) => {
      if (!this.active.has(a)) return;
      this.active.delete(a);
      if (r && r.available === false) { set.unavailable = r.why || 'Trends are not available for this recording.'; chunk.state = 'none'; this.onUpdate(); return; }
      if (r && r.n_epochs && r.n_epochs !== set.n) this.resize(set, r.n_epochs);
      set.apply(r, this.now());
      this.onUpdate();
      this.pump();
    }, (err) => {
      if (!this.active.has(a)) return;
      this.active.delete(a);
      if (err && err.name === 'AbortError') { chunk.state = 'none'; return; }
      const m = /at most (\d+) epochs/.exec((err && err.message) || '');
      if (m && +m[1] > 0 && +m[1] < set.chunkSize) {
        chunk.state = 'none';
        set.rechunk(+m[1]);
        this.pump();
        return;
      }
      chunk.state = 'error';
      set.error = err || new Error('failed');
      this.onUpdate();
    });
  }

  /** The service counts a different number of epochs than estimated: start the set again at its count. */
  resize(set, n) {
    const fresh = new TrendSet(set.key, set.epoch, n, set.chunkSize);
    Object.assign(set, fresh);
  }
}
