// Model overlay logic: window grid, token lookup, run cache and scheduler. No DOM.

import { lowerBound } from './util.js';

/** Grid offset in [0, window_s) that makes a window start at time t. */
export function offsetFor(t, windowS) {
  const o = t % windowS;
  return o < 0 ? o + windowS : o;
}

/**
 * Windows of the grid overlapping [t0, t1]: [{k, start, end, full}], where window k is
 * [offset + k*W, offset + (k+1)*W) and `full` says it ends inside the recording.
 */
export function gridWindows(t0, t1, windowS, offset, duration, cap = 4000) {
  const out = [];
  if (!(windowS > 0)) return out;
  const k0 = Math.max(0, Math.floor((Math.max(0, t0) - offset) / windowS));
  const k1 = Math.floor((Math.min(duration, t1) - offset) / windowS);
  for (let k = k0; k <= k1 && out.length < cap; k++) {
    const start = offset + k * windowS, end = start + windowS;
    if (end <= t0 || start >= duration || start > t1) continue;
    out.push({ k, start, end, full: end <= duration + 1e-6 });
  }
  return out;
}

/** Window index and token index under time t; null outside the grid. */
export function tokenAt(t, model, offset, duration) {
  const W = model.window_s;
  if (!(W > 0) || t < offset || t > duration) return null;
  const k = Math.floor((t - offset) / W);
  const local = t - (offset + k * W);
  const edges = model.token_edges_s || [];
  let j = lowerBound(edges, local + 1e-12) - 1;
  if (j < 0) j = 0;
  if (j >= edges.length - 1) j = Math.max(0, edges.length - 2);
  return { k, j, local };
}

/** Same lookup in a run result's own edges for one row. */
export function tokenIndexIn(edges, local) {
  let j = lowerBound(edges, local + 1e-12) - 1;
  return Math.max(0, Math.min(edges.length - 2, j));
}

/** Smallest token width in seconds (for fading token lines in). */
export function minTokenWidth(edges) {
  let m = Infinity;
  for (let i = 1; i < edges.length; i++) m = Math.min(m, edges[i] - edges[i - 1]);
  return Number.isFinite(m) ? m : 0;
}

/** Normalising max of `change` over all rows of a run (and change_all). */
export function runMax(run) {
  let m = 0;
  for (const r of run.rows || []) for (const c of r.change || []) if (c > m) m = c;
  for (const c of (run.change_all && run.change_all.change) || []) if (c > m) m = c;
  return m;
}

/**
 * Where a change value sits between the smallest and the largest change of its own scale, 0..1. The first token
 * of a row has no predecessor (its change is 0 by definition) and is left out of the scale. Cached on the run.
 * `rows` is the per-channel scale, `all` the scale of the channel-averaged tokens, which move much less.
 */
export function runScale(run) {
  if (run._scale) return run._scale;
  const range = (lists) => {
    let lo = Infinity, hi = -Infinity;
    for (const l of lists) for (let i = 1; i < l.length; i++) { const c = l[i]; if (c < lo) lo = c; if (c > hi) hi = c; }
    if (!(hi > lo)) return { lo: 0, hi: hi > 0 ? hi : 1 };
    return { lo, hi };
  };
  const rows = range((run.rows || []).map((r) => r.change || []));
  const all = range([(run.change_all && run.change_all.change) || []]);
  const s = { rows, all };
  Object.defineProperty(run, '_scale', { value: s, enumerable: false });
  return s;
}
export const scaled = (c, sc) => Math.min(1, Math.max(0, (c - sc.lo) / (sc.hi - sc.lo)));

export const runKey = (model, ds, rec, t0) => `${model}|${ds}|${rec}|${t0.toFixed(6)}`;

/** Runs model windows at most `maxConcurrent` at a time and caches the results. */
export class ModelRunner {
  constructor({ run, maxConcurrent = 6, onChange = () => {} }) {
    this.runFn = run;
    this.maxConcurrent = maxConcurrent;
    this.onChange = onChange;
    this.entries = new Map();   // key -> {status: 'queued'|'running'|'ok'|'error', result, error}
    this.queue = [];            // [{key, params}]
    this.running = 0;
  }
  get(key) { return this.entries.get(key) || null; }
  get busy() { return this.running > 0 || this.queue.length > 0; }

  /** Queue windows (dropping earlier queued ones that have not started). */
  request(list) {
    for (const q of this.queue) {
      const e = this.entries.get(q.key);
      if (e && e.status === 'queued') this.entries.delete(q.key);
    }
    this.queue = [];
    for (const r of list) {
      const e = this.entries.get(r.key);
      if (e && e.status !== 'error') continue;
      this.entries.set(r.key, { status: 'queued' });
      this.queue.push(r);
    }
    this.pump();
    this.onChange();
  }

  clear() { this.entries.clear(); this.queue = []; }

  pump() {
    while (this.running < this.maxConcurrent && this.queue.length) {
      const r = this.queue.shift();
      const e = { status: 'running', started: Date.now() };
      this.entries.set(r.key, e);
      this.running++;
      Promise.resolve().then(() => this.runFn(r.params)).then((result) => {
        e.status = 'ok'; e.result = result;
      }, (err) => {
        e.status = 'error'; e.error = err;
      }).finally(() => {
        this.running--;
        this.pump();
        this.onChange();
      });
    }
  }
}
