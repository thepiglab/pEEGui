// Predictions: the pure parts. Which heads a recording can feed, the windows a run reads, the results of one
// recording and encoder (PredictSet), the expert's class of a window, agreement counts, stepping between marked
// stretches, the hover readout, the URL hash keys and the URLs of the published files. No DOM; drawing is in
// plot.js, the worker client in predict-engine.js, the panel in predict-panel.js. See DESIGN in the Model tab.

import { ENCODERS, HEADS, SPACE, RUNTIME, LICENCE } from './predict-registry.js';
import { normChannel, electrodesOf, electrodeSide } from './channels.js';
import { normStage, STAGE_ORDER } from './annotations.js';

export { ENCODERS, HEADS, SPACE, RUNTIME, LICENCE };

export const PRECISIONS = ['int8', 'f16'];
export const MARKS = [0.5, 0.7, 0.9];
export const MAX_LANES = 5;
export const VIEW_CAP = 24;          // windows per window length on a View run
export const VIEW_CAP_SLOW = 8;      // ... when the measured speed is above 5 s a window
export const MARGIN_S = 6;           // conditioning margin either side of a span (the longest filter is ~11 s)
export const SPAN_WINDOWS = 12;      // windows per span sent to the worker
export const FADE_MS = 150;
export const DEFAULT_ENCODER = 'xl-clin';

const ENC_BY_ID = new Map(ENCODERS.map((e) => [e.id, e]));
const HEAD_BY_ID = new Map(HEADS.map((h) => [h.id, h]));
export const encoderById = (id) => ENC_BY_ID.get(id) || null;
export const headById = (id) => HEAD_BY_ID.get(id) || null;

// ---------------------------------------------------------------------------
// URLs of the published files

const HF = 'https://huggingface.co';
export function bundleUrl(enc, precision = 'int8') {
  const f = enc.files[precision] || enc.files.int8;
  return `${HF}/${enc.repo}/resolve/${enc.commit}/${f.file}`;
}
export function headUrl(enc, task) {
  if (enc.heads.space) return `${HF}/spaces/${SPACE.repo}/resolve/${SPACE.commit}/${enc.heads.space}${task}.json`;
  return `${HF}/${enc.repo}/resolve/${enc.commit}/${enc.heads.repo}${task}.json`;
}
export const cardUrl = (enc) => `${HF}/${enc.repo}`;
/** The same-origin runtime file of one build, against the page's base URL. */
export function runtimeUrl(base, build, file = 'eegfm_wasm.js') {
  return new URL(`${RUNTIME.base}${build}/${file}`, base).href;
}
/** Bundle facts for the worker. */
export function bundleOf(enc, precision = 'int8') {
  const f = enc.files[precision] || enc.files.int8;
  return { key: `${enc.id}.${precision}`, url: bundleUrl(enc, precision), bytes: f.bytes, sha256: f.sha256, dot7: !!f.dot7 };
}
export const encKey = (encId, precision) => `${encId}.${precision}`;

// ---------------------------------------------------------------------------
// Heads: parsing (the scores block is never kept) and application

/** A head file as the page keeps it: typed arrays, no `scores`. Throws when the file does not fit the registry. */
export function parseHead(json, meta, d) {
  if (!json || typeof json !== 'object') throw new Error('not a head file');
  const { scores, apply, ...h } = json;   // eslint-disable-line no-unused-vars
  void scores; void apply;
  const D = h.mean ? h.mean.length : 0;
  const nOut = h.coef_shape ? h.coef_shape[0] : 0;
  if (!D || (d && D !== d)) throw new Error(`head ${meta ? meta.id : ''} has ${D} features, the encoder ${d}`);
  if (!h.coef || h.coef.length !== nOut * D || !h.intercept || h.intercept.length !== nOut) throw new Error('head arrays do not match their shape');
  if (h.link !== 'sigmoid' && h.link !== 'softmax') throw new Error(`unknown head link ${h.link}`);
  return {
    task: h.task, link: h.link, n: h.n_classes, present: (h.present_classes || []).slice(), D, nOut,
    mean: Float64Array.from(h.mean), scale: Float64Array.from(h.scale), coef: Float64Array.from(h.coef),
    intercept: Float64Array.from(h.intercept),
    window: { C: h.window && h.window.C, T: h.window && h.window.T, ch_ids: h.window && h.window.ch_ids },
  };
}

/** Class probabilities [n] from a pooled feature vector: the head file's own rule. */
export function applyHead(h, f) {
  const D = h.D, nOut = h.nOut;
  const logits = new Float64Array(nOut);
  for (let k = 0; k < nOut; k++) logits[k] = h.intercept[k];
  for (let i = 0; i < D; i++) {
    const z = (f[i] - h.mean[i]) / h.scale[i];
    for (let k = 0; k < nOut; k++) logits[k] += h.coef[k * D + i] * z;
  }
  const p = new Float64Array(h.n);
  const pres = h.present;
  if (h.link === 'sigmoid') {
    const p1 = 1 / (1 + Math.exp(-logits[0]));
    p[pres[0]] = 1 - p1;
    p[pres[1]] = p1;
  } else {
    let mx = -Infinity;
    for (const v of logits) mx = Math.max(mx, v);
    let sum = 0;
    const e = Array.from(logits, (v) => Math.exp(v - mx));
    for (const v of e) sum += v;
    pres.forEach((c, k) => { p[c] = e[k] / sum; });
  }
  return p;
}

/** Index of the largest probability. */
export function argmax(p) {
  let b = 0;
  for (let i = 1; i < p.length; i++) if (p[i] > p[b]) b = i;
  return b;
}

/** The model's class for a window: binary heads by the mark (on the positive class), the others by argmax. */
export function modelClass(head, p, mark = 0.5) {
  if (head.kind === 'binary') return p[1] >= mark ? 1 : 0;
  return argmax(p);
}

/** Is the window "marked": above the mark (binary), a top class other than the none class (stacked, pair). */
export function isMarked(head, p, mark = 0.5) {
  if (head.kind === 'binary') return p[1] >= mark;
  if (head.kind === 'stages') return false;
  const c = argmax(p);
  return head.noneClass < 0 || c !== head.noneClass;
}

// ---------------------------------------------------------------------------
// Channels: which recorded channels feed a head

/**
 * How a head's channels come from a recording. recChannels: [{name, kind}] as recorded (the `raw` montage).
 * Each needed channel is a recorded channel, the difference of two recorded single-electrode channels (a bipolar
 * pair from a referential recording), or zeros (the head's '<unk>' slots). Returns {ok, sources: [{a, b}] (indexes
 * into recChannels, b = -1 for none, a = -1 for zeros), missing: [names]}.
 */
export function channelPlan(recChannels, head) {
  const eeg = recChannels.map((c, i) => ({ i, kind: c.kind, n: normChannel(c.name) }))
    .filter((c) => !c.kind || c.kind === 'eeg');
  const byName = new Map();
  for (const c of eeg) if (!byName.has(c.n)) byName.set(c.n, c.i);
  const single = (e) => { const i = byName.get(e); return i == null || e.includes('-') ? -1 : i; };
  const sources = [], missing = [];
  for (const want of head.channels) {
    if (want === '<unk>') { sources.push({ a: -1, b: -1 }); continue; }
    const n = normChannel(want);
    const direct = byName.get(n);
    if (direct != null) { sources.push({ a: direct, b: -1 }); continue; }
    const parts = n.split('-');
    if (parts.length === 2) {
      const a = single(parts[0]), b = single(parts[1]);
      if (a >= 0 && b >= 0) { sources.push({ a, b }); continue; }
    }
    missing.push(want);
    sources.push(null);
  }
  return { ok: missing.length === 0, sources, missing };
}

/** {ok, why}: can this head run on this recording with this encoder? why is the greyed row's reason. */
export function headAvailability(recChannels, enc, head) {
  if (!enc || !enc.tasks.includes(head.id)) return { ok: false, why: 'not made for this encoder', kind: 'encoder' };
  if (!recChannels) return { ok: false, why: '', kind: 'recording' };
  const plan = channelPlan(recChannels, head);
  if (!plan.ok) return { ok: false, why: head.needs, kind: 'electrodes', missing: plan.missing };
  return { ok: true, why: '' };
}

/** Recorded channels the plan reads, in order, and the plan's sources re-indexed into that list. */
export function readList(recChannels, plan) {
  const idx = [];
  const at = new Map();
  const use = (i) => { if (i < 0) return -1; if (!at.has(i)) { at.set(i, idx.length); idx.push(i); } return at.get(i); };
  const sources = plan.sources.map((s) => ({ a: use(s.a), b: use(s.b) }));
  return { names: idx.map((i) => recChannels[i].name), sources };
}

/** Build the head's [C, N] input from fetched rows [R, N] (sources as readList gives them). */
export function assemble(rows, N, sources) {
  const C = sources.length;
  const x = new Float32Array(C * N);
  sources.forEach((s, c) => {
    if (s.a < 0) return;
    const a = rows.subarray(s.a * N, (s.a + 1) * N);
    const o = c * N;
    if (s.b < 0) x.set(a, o);
    else { const b = rows.subarray(s.b * N, (s.b + 1) * N); for (let i = 0; i < N; i++) x[o + i] = a[i] - b[i]; }
  });
  return x;
}

/** One encoder pass serves every head with the same window length and the same channels in the same order. */
export const passKey = (head) => `${head.T}:${head.channels.join(',')}`;

/** How many of the 19 standard electrodes a recording has (for the too-few-electrodes block). */
export const STANDARD_19 = ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'O2'];
export function electrodesPresent(recChannels) {
  const have = new Set();
  for (const c of recChannels) {
    if (c.kind && c.kind !== 'eeg') continue;
    for (const e of electrodesOf(c.name)) have.add(e);
  }
  return have;
}

// ---------------------------------------------------------------------------
// Windows

/** The finest of 2, 5, 10 s (scaled by window / 10) that keeps a span at or under `cap` windows; else the window. */
export function hopFor(span, windowS, cap = VIEW_CAP) {
  for (const f of [0.2, 0.5, 1]) {
    const h = +(f * windowS).toFixed(6);
    if (span / h <= cap) return h;
  }
  return windowS;
}

/** Window starts (k * hop) whose centre is in [t0, t1] and that lie inside the recording. */
export function windowsFor(t0, t1, duration, windowS, hop) {
  const out = [];
  const k0 = Math.max(0, Math.ceil((t0 - windowS / 2) / hop - 1e-9));
  const k1 = Math.floor((t1 - windowS / 2) / hop + 1e-9);
  for (let k = k0; k <= k1; k++) {
    const s = +(k * hop).toFixed(6);
    if (s + windowS > duration + 1e-6) break;
    out.push(s);
  }
  return out;
}

/** Order starts by distance of their centre from c (nearest first; ties left first). */
export function centreOut(starts, windowS, c) {
  return starts.slice().sort((a, b) => Math.abs(a + windowS / 2 - c) - Math.abs(b + windowS / 2 - c) || a - b);
}

/** Split starts (sorted) into runs of at most n consecutive windows. */
export function chunkStarts(starts, n = SPAN_WINDOWS) {
  const out = [];
  for (let i = 0; i < starts.length; i += n) out.push(starts.slice(i, i + n));
  return out;
}

/** chunk indices outward from the one nearest `centre`: c, c+1, c-1, ... */
export function nearestFirst(chunks, windowS, centre) {
  if (!chunks.length) return [];
  let c = 0, bd = Infinity;
  chunks.forEach((ch, i) => {
    const m = (ch[0] + ch[ch.length - 1] + windowS) / 2;
    if (Math.abs(m - centre) < bd) { bd = Math.abs(m - centre); c = i; }
  });
  const order = [c];
  for (let d = 1; order.length < chunks.length; d++) {
    if (c + d < chunks.length) order.push(c + d);
    if (c - d >= 0) order.push(c - d);
  }
  return order.map((i) => chunks[i]);
}

/**
 * The plan of a run: per pass (heads that share window and channels) the window starts to read.
 * scope: 'view' | 'selection' | 'recording'; range: [t0, t1] of the view or the selection; cap: View cap.
 * Returns [{key, T, window_s, hop, starts, heads: [ids]}].
 */
export function planRun(heads, scope, range, duration, { cap = VIEW_CAP } = {}) {
  const passes = new Map();
  for (const h of heads) {
    const k = passKey(h);
    if (!passes.has(k)) passes.set(k, { key: k, T: h.T, window_s: h.window_s, heads: [] });
    passes.get(k).heads.push(h.id);
  }
  const out = [];
  for (const p of passes.values()) {
    const [a, b] = scope === 'recording' ? [0, duration] : range;
    const hop = scope === 'recording' ? p.window_s : hopFor(b - a, p.window_s, cap);
    let starts = windowsFor(a, b, duration, p.window_s, hop);
    if (scope === 'view') starts = centreOut(starts, p.window_s, (a + b) / 2);
    out.push({ ...p, hop, starts });
  }
  return out;
}

/** "23 windows, one every 5 s" / "240 windows of 30 s" / "23 windows of 10 s and 4 of 30 s". */
export function describePlan(plan) {
  const ps = plan.filter((p) => p.starts.length);
  if (!ps.length) return 'No whole window here';
  if (ps.length === 1) {
    const p = ps[0], n = p.starts.length;
    if (Math.abs(p.hop - p.window_s) < 1e-6) return `${n} window${n === 1 ? '' : 's'} of ${fmtS(p.window_s)} s`;
    return `${n} window${n === 1 ? '' : 's'}, one every ${fmtS(p.hop)} s`;
  }
  return ps.map((p, i) => `${p.starts.length}${i === 0 ? ` window${p.starts.length === 1 ? '' : 's'}` : ''} of ${fmtS(p.window_s)} s`)
    .join(', ').replace(/, ([^,]*)$/, ' and $1');
}
const fmtS = (x) => String(+(+x).toFixed(2));

/** Seconds as the panel says them: "about 30 s", "about 3 min", "2 min 52 s" (exact). */
export function fmtDuration(s, about = true) {
  if (!(s >= 0)) return '';
  if (about) {
    if (s < 1.5) return 'about 1 s';
    if (s < 60) return `about ${Math.round(s / (s < 20 ? 1 : 5)) * (s < 20 ? 1 : 5)} s`;
    const m = s / 60;
    if (m < 60) return `about ${Math.round(m)} min`;
    const h = Math.floor(m / 60), r = Math.round(m - 60 * h);
    return `about ${h} h${r ? ` ${r} min` : ''}`;
  }
  if (s < 60) return `${Math.max(1, Math.round(s))} s`;
  const m = Math.floor(s / 60), r = Math.round(s - 60 * m);
  if (m < 60) return r ? `${m} min ${r} s` : `${m} min`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}

// ---------------------------------------------------------------------------
// Results of one recording read by one encoder

/**
 * Embeddings per pass and window start, the heads' probabilities computed from them on demand, and the cells as
 * drawn: one per window, as wide as the finest hop it was read at, centred on the window's centre.
 */
export class PredictSet {
  constructor(key, { encoder, precision, duration }) {
    this.key = key;
    this.encoder = encoder;
    this.precision = precision;
    this.duration = duration;
    this.passes = new Map();     // passKey -> {T, window_s, wins: Map(startKey -> win)}
    this.version = 0;
    this.reading = null;         // {pass, start} being read now
    this.queued = new Map();     // passKey -> Set of start keys queued (a recording job)
    this.failed = null;          // {pass, start}
  }

  pass(key, windowS) {
    let p = this.passes.get(key);
    if (!p) { p = { key, window_s: windowS, wins: new Map(), cells: null, cellsVersion: -1 }; this.passes.set(key, p); }
    return p;
  }

  /** Note that windows will be read at `hop` (their cells narrow to the finest hop asked for). */
  want(key, windowS, starts, hop) {
    const p = this.pass(key, windowS);
    for (const s of starts) {
      const w = p.wins.get(sk(s));
      if (w && hop < w.hop) { w.hop = hop; this.version++; }
    }
  }

  has(key, start) { const p = this.passes.get(key); return !!(p && p.wins.has(sk(start))); }

  /** Store one window's pooled embedding. */
  put(key, windowS, start, hop, emb, now = 0) {
    const p = this.pass(key, windowS);
    const k = sk(start);
    const old = p.wins.get(k);
    p.wins.set(k, { t0: start, hop: old ? Math.min(old.hop, hop) : hop, emb, at: now, probs: new Map() });
    const q = this.queued.get(key);
    if (q) q.delete(k);
    this.version++;
  }

  get size() { let n = 0; for (const p of this.passes.values()) n += p.wins.size; return n; }

  /** Probabilities of a head in a window (computed once per window and head). */
  probs(win, headId, parsed) {
    let p = win.probs.get(headId);
    if (!p && parsed) { p = applyHead(parsed, win.emb); win.probs.set(headId, p); }
    return p || null;
  }

  /**
   * The cells of a pass as drawn and counted: finer hops win where they overlap coarser ones (a coarser window
   * whose centre lies in a finer cell is left out). Sorted by start. Cached per version.
   */
  cells(key) {
    const p = this.passes.get(key);
    if (!p) return [];
    if (p.cellsVersion === this.version && p.cells) return p.cells;
    const all = [...p.wins.values()].sort((a, b) => a.hop - b.hop || a.t0 - b.t0);
    const kept = [];
    const covered = [];   // [a, b] of kept cells
    for (const w of all) {
      const c = w.t0 + p.window_s / 2;
      if (covered.some(([a, b]) => c > a + 1e-6 && c < b - 1e-6)) continue;
      kept.push(w);
      covered.push([c - w.hop / 2, c + w.hop / 2]);
    }
    kept.sort((a, b) => a.t0 - b.t0);
    p.cells = kept; p.cellsVersion = this.version;
    return kept;
  }

  /** The cell of a pass whose extent contains t (or null). */
  cellAt(key, t) {
    const p = this.passes.get(key);
    if (!p) return null;
    const cells = this.cells(key);
    let best = null;
    for (const w of cells) {
      const c = w.t0 + p.window_s / 2;
      if (t >= c - w.hop / 2 && t < c + w.hop / 2 && (!best || w.hop < best.hop)) best = w;
    }
    return best;
  }

  /** 0..1 fade-in of a window at time now. */
  fade(win, now) { return win.at ? Math.min(1, Math.max(0, (now - win.at) / FADE_MS)) : 1; }
}
const sk = (s) => Math.round(s * 1000);
export const startKey = sk;

// ---------------------------------------------------------------------------
// Expert labels: which track a head is compared with, and the expert's class of a window

const SEIZURE_WORDS = new Set(['seizure', 'seiz', 'sz', 'fnsz', 'gnsz', 'spsz', 'cpsz', 'absz', 'tnsz', 'cnsz', 'tcsz', 'atsz', 'mysz', 'nesz']);
/** A label's concept: 'seizure', 'lpd', 'gpd', 'lrda', 'grda', 'other', 'event', or the normalised text. */
export function normConcept(label) {
  const s = String(label || '').toLowerCase().trim().replace(/[_\s]+/g, ' ');
  const w = s.replace(/[^a-z]/g, '');
  if (SEIZURE_WORDS.has(w) || /^seizures?$/.test(s)) return 'seizure';
  if (['lpd', 'gpd', 'lrda', 'grda'].includes(w)) return w;
  if (['other', 'noevent', 'none', 'background', 'bckg', 'control', 'notseizure'].includes(w)) return 'other';
  if (w === 'event') return 'event';
  return s;
}
/** Concepts with a fixed annotation colour (index into --a1..--a8), the same in expert and model lanes. */
export const PINNED = new Map([['seizure', 0], ['lpd', 1], ['gpd', 2], ['lrda', 3], ['grda', 6], ['other', 4], ['event', 5]]);

/** The expert track a head is compared with (by concept), or null. */
export function expertTrack(head, tracks) {
  if (!head.expert) return null;
  const ts = tracks.filter((t) => t.items && t.items.length);
  if (head.expert === 'seizure') {
    return ts.find((t) => (t.kind === 'intervals' || t.kind === 'events') && t.items.some((it) => normConcept(it.label) === 'seizure')) || null;
  }
  if (head.expert === 'votes') {
    return ts.find((t) => t.kind === 'votes' && (t.labels || []).filter((l) => ['seizure', 'lpd', 'gpd', 'lrda', 'grda'].includes(normConcept(l))).length >= 4) || null;
  }
  if (head.expert === 'stages') return ts.find((t) => t.kind === 'stages') || null;
  if (head.expert.startsWith('nmt')) {
    return ts.find((t) => t.kind === 'events' && t.items.some((it) => it.text != null || it.channels || nmtType(it.label) != null)) || null;
  }
  return null;
}

/**
 * The expert's class index (into head.classes) of the window [t0, t1), or null where the expert says nothing.
 * Events and intervals: the label covering at least half the window (none: the negative class); votes: the top
 * vote of the item covering at least half; stages: the stage at the window's centre.
 */
export function expertClass(head, track, t0, t1) {
  if (!track) return null;
  const half = (t1 - t0) / 2;
  const cover = (it) => Math.min(t1, it.t1) - Math.max(t0, it.t0);
  if (head.expert === 'seizure') {
    const hit = track.items.some((it) => normConcept(it.label) === 'seizure' && cover(it) >= half - 1e-9);
    return hit ? 1 : 0;
  }
  if (head.expert === 'votes') {
    const it = track.items.find((x) => cover(x) >= half - 1e-9);
    if (!it || !it.votes) return null;
    let best = -1, bv = -1;
    it.votes.forEach((v, i) => { if (v > bv) { bv = v; best = i; } });
    if (best < 0 || bv <= 0) return null;
    const c = normConcept(track.labels[best]);
    const i = head.classes.findIndex((k) => normConcept(k) === c);
    return i >= 0 ? i : null;
  }
  if (head.expert === 'stages') {
    const c = (t0 + t1) / 2;
    const it = track.items.find((x) => x.t0 <= c && c < x.t1);
    const st = it ? normStage(it.label) : null;
    if (!st) return null;
    const i = head.classes.indexOf(st);
    return i >= 0 ? i : null;
  }
  // NMT events: short marks; any inside the window counts.
  const inside = track.items.filter((it) => it.t1 >= t0 && it.t0 < t1);
  if (head.expert === 'nmt_event') return inside.length ? 1 : 0;
  if (!inside.length) return null;
  if (head.expert === 'nmt_type') {
    const k = nmtType(inside[0].text || inside[0].label);
    const i = k ? head.classes.indexOf(k) : -1;
    return i >= 0 ? i : null;
  }
  if (head.expert === 'nmt_side') {
    let l = 0, r = 0;
    for (const it of inside) for (const ch of it.channels || (it.channel ? [it.channel] : labelElectrodes(it.label))) {
      for (const e of electrodesOf(ch)) { const s = electrodeSide(e); if (s === 'L') l++; else if (s === 'R') r++; }
    }
    if (l === r) return null;
    return l > r ? 0 : 1;
  }
  return null;
}

/** An NMT event's kind from its text: delta waves, polyspike, spike and wave, sharp wave, slow wave (or null). */
export function nmtType(text) {
  const s = String(text || '').toLowerCase().replace(/\(.*\)/, '');
  if (/delta/.test(s)) return 'delta_waves';
  if (/poly\s*-?spike/.test(s)) return 'polyspike';
  if (/spike/.test(s) && /wave/.test(s)) return 'spike_wave';
  if (/sharp/.test(s)) return 'sharp_wave';
  if (/slow/.test(s)) return 'slow_wave';
  return null;
}
/** Electrodes named in brackets after a label: "sharp wave (C4 P3)" -> ["C4", "P3"]. */
const labelElectrodes = (label) => { const m = /\(([^)]*)\)/.exec(String(label || '')); return m ? m[1].split(/[\s,]+/).filter(Boolean) : []; };

/** Label of an expert class for the panel: "seizure", "N3", "LPD 3" (votes with the count). */
export function expertLabel(head, track, t0, t1) {
  const c = expertClass(head, track, t0, t1);
  if (c == null) return null;
  if (head.expert === 'votes') {
    const it = track.items.find((x) => Math.min(t1, x.t1) - Math.max(t0, x.t0) >= (t1 - t0) / 2 - 1e-9);
    const n = it && it.votes ? Math.max(...it.votes) : 0;
    return { cls: c, text: `${head.labels[c]} ${n}`, votes: true };
  }
  return { cls: c, text: head.kind === 'binary' && c === 0 ? 'none' : head.labels[c] };
}

// ---------------------------------------------------------------------------
// Agreement, recording-level shares, selections, stepping

/**
 * Counts over the cells of a head's pass whose centre is in [t0, t1]: {n, agree, modelOnly, expertOnly, differ,
 * compared} (compared: windows the expert labels; binary heads split disagreement into model-only / expert-only).
 */
export function agreement(set, head, parsed, track, t0, t1, mark = 0.5) {
  const out = { n: 0, compared: 0, agree: 0, modelOnly: 0, expertOnly: 0, differ: 0 };
  if (!set || !parsed) return out;
  const key = passKey(head);
  const p = set.passes.get(key);
  if (!p) return out;
  for (const w of set.cells(key)) {
    const c = w.t0 + p.window_s / 2;
    if (c < t0 || c > t1) continue;
    out.n++;
    const e = expertClass(head, track, w.t0, w.t0 + p.window_s);
    if (e == null) continue;
    out.compared++;
    const m = modelClass(head, set.probs(w, head.id, parsed), mark);
    if (m === e) out.agree++;
    else {
      out.differ++;
      if (head.kind === 'binary') { if (m === 1) out.modelOnly++; else out.expertOnly++; }
    }
  }
  return out;
}

/** Over [t0, t1]: {n, mean (of the positive class, binary), above (windows at or above the mark), top: {cls, share}}. */
export function summarise(set, head, parsed, t0, t1, mark = 0.5) {
  const out = { n: 0, mean: NaN, above: 0, top: null, means: null };
  if (!set || !parsed) return out;
  const key = passKey(head);
  const p = set.passes.get(key);
  if (!p) return out;
  const counts = new Float64Array(parsed.n), sums = new Float64Array(parsed.n);
  for (const w of set.cells(key)) {
    const c = w.t0 + p.window_s / 2;
    if (c < t0 || c > t1) continue;
    const pr = set.probs(w, head.id, parsed);
    out.n++;
    for (let i = 0; i < pr.length; i++) sums[i] += pr[i];
    counts[argmax(pr)]++;
    if (head.kind === 'binary' && pr[1] >= mark) out.above++;
  }
  if (!out.n) return out;
  out.means = Array.from(sums, (s) => s / out.n);
  out.mean = head.kind === 'binary' ? out.means[1] : NaN;
  const tc = argmax(counts);
  out.top = { cls: tc, share: counts[tc] / out.n };
  return out;
}

/**
 * Next (dir 1) or previous (dir -1) marked stretch after / before t among the heads shown: a run of windows above
 * the mark (binary), with a top class other than the none class (stacked, pair), or a stage change (stages). Only
 * read windows count. Returns {t0, t1, head} of the stretch, or null.
 * heads: [{head, parsed, mark}].
 */
export function stepMarked(set, heads, t, dir, eps = 1e-3) {
  let best = null;
  for (const { head, parsed, mark } of heads) {
    if (!parsed) continue;
    const key = passKey(head);
    const p = set && set.passes.get(key);
    if (!p) continue;
    const cells = set.cells(key);
    const runs = [];
    let cur = null, prevTop = null;
    for (const w of cells) {
      const pr = set.probs(w, head.id, parsed);
      const c = w.t0 + p.window_s / 2, a = c - w.hop / 2, b = c + w.hop / 2;
      if (head.kind === 'stages') {
        const top = argmax(pr);
        if (prevTop != null && top !== prevTop) runs.push({ t0: a, t1: b, head: head.id });
        prevTop = top;
        continue;
      }
      const on = isMarked(head, pr, mark);
      if (on && cur && a <= cur.t1 + 1e-6) cur.t1 = b;
      else if (on) { cur = { t0: a, t1: b, head: head.id }; runs.push(cur); }
      else cur = null;
    }
    for (const r of runs) {
      if (dir > 0 && r.t0 > t + eps && (!best || r.t0 < best.t0)) best = r;
      if (dir < 0 && r.t1 < t - eps && (!best || r.t1 > best.t1)) best = r;
    }
  }
  return best;
}

/** The next mark after `cur` (0.5 -> 0.7 -> 0.9 -> 0.5). */
export function nextMark(cur, dir = 1) {
  const i = MARKS.indexOf(cur);
  return MARKS[((i < 0 ? 0 : i + dir) % MARKS.length + MARKS.length) % MARKS.length];
}

/** Hover readout for one head at t: {win, cls, text} ("seizure 0.96", "LPD 0.89", "N3 0.72") or null. */
export function predictReadout(set, head, parsed, t, mark = 0.5) {
  if (!set || !parsed) return null;
  const key = passKey(head);
  const w = set.cellAt(key, t);
  if (!w) return null;
  const pr = set.probs(w, head.id, parsed);
  const c = head.kind === 'binary' ? 1 : argmax(pr);
  void mark;
  return { win: w, window_s: set.passes.get(key).window_s, cls: c, p: pr[c], text: `${head.labels[c]} ${pr[c].toFixed(2)}` };
}

// ---------------------------------------------------------------------------
// URL hash: pe (encoder, ".f16" for full precision), ph (heads shown), pm (marks not 0.5), ps (strip rows hidden)

export function encodePredict(st) {
  const out = [];
  if (st.pe && encoderById(st.pe)) out.push(['pe', st.pe + (st.pp === 'f16' ? '.f16' : '')]);
  const heads = HEADS.filter((h) => (st.ph || []).includes(h.id)).map((h) => h.id);
  if (heads.length) out.push(['ph', heads.join(',')]);
  const marks = Object.entries(st.pm || {}).filter(([id, v]) => headById(id) && MARKS.includes(v) && v !== 0.5)
    .sort((a, b) => HEADS.indexOf(headById(a[0])) - HEADS.indexOf(headById(b[0])));
  if (marks.length) out.push(['pm', marks.map(([id, v]) => `${id}:${v}`).join(',')]);
  const ps = HEADS.filter((h) => (st.ps || []).includes(h.id)).map((h) => h.id);
  if (ps.length) out.push(['ps', ps.join(',')]);
  return out;
}

/** raw: {key: value} of the hash. Unknown encoders, heads and marks are dropped. */
export function decodePredict(raw) {
  const st = { pe: '', pp: 'int8', ph: [], pm: {}, ps: [] };
  if (raw.pe) {
    const [id, prec] = String(raw.pe).split('.');
    if (encoderById(id)) { st.pe = id; st.pp = prec === 'f16' ? 'f16' : 'int8'; }
  }
  const ids = (v) => String(v || '').split(',').filter((id) => headById(id));
  if (raw.ph) st.ph = HEADS.map((h) => h.id).filter((id) => ids(raw.ph).includes(id)).slice(0, MAX_LANES);
  if (raw.ps) st.ps = ids(raw.ps);
  if (raw.pm) {
    for (const part of String(raw.pm).split(',')) {
      const [id, v] = part.split(':');
      const x = Number(v);
      if (headById(id) && MARKS.includes(x)) st.pm[id] = x;
    }
  }
  return st;
}

// ---------------------------------------------------------------------------
// Small formatting helpers shared by the panel and the canvas

/** "01:50–02:00" (minutes and seconds under an hour, else H:MM:SS). */
export function windowRange(t0, t1) {
  const f = (t) => {
    const s = Math.round(t), h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, x = s % 60;
    const p = (n) => String(n).padStart(2, '0');
    return t1 >= 3600 ? `${h}:${p(m)}:${p(x)}` : `${p(m)}:${p(x)}`;
  };
  return `${f(t0)}–${f(t1)}`;
}

/** Megabytes as the panel shows them: "292 MB". */
export const fmtMB = (b) => `${Math.round(b / 1e6)} MB`;

/** Stage rows of a stages lane: the expert hypnogram's order. */
export const STAGE_ROWS = STAGE_ORDER;
