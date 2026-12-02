// Tile maths (pure) and the tile cache + request scheduler.

import { clamp } from './util.js';

export const binSeconds = (level, fs) => Math.pow(2, level) / fs;
export const tileSeconds = (level, fs, bins) => bins * Math.pow(2, level) / fs;

/**
 * Level with at least one bin per device pixel:
 *   L = max(0, floor(log2(span * fs / (plotWidthPx * dpr)))), capped at maxLevel.
 */
export function chooseLevel(span, fs, plotWidthPx, dpr, maxLevel) {
  const px = Math.max(1, plotWidthPx * (dpr || 1));
  const r = span * fs / px;
  if (!(r > 0) || !Number.isFinite(r)) return 0;
  return clamp(Math.floor(Math.log2(r) + 1e-9), 0, maxLevel);
}

/** Number of tiles at `level` needed to cover `duration` seconds. */
export function tileCount(level, fs, bins, duration) {
  return Math.max(1, Math.ceil(duration / tileSeconds(level, fs, bins) - 1e-9));
}

/** Inclusive range [i0, i1] of tile indexes at `level` overlapping [t0, t1). Empty -> null. */
export function tileRange(t0, t1, level, fs, bins, duration) {
  const ts = tileSeconds(level, fs, bins);
  const last = tileCount(level, fs, bins, duration) - 1;
  const a = Math.max(0, t0), b = Math.min(duration, t1);
  if (!(b > a)) return null;
  const i0 = clamp(Math.floor(a / ts), 0, last);
  const i1 = clamp(Math.ceil(b / ts) - 1, 0, last);
  return i1 >= i0 ? [i0, i1] : null;
}

/**
 * Tiles to request for a view, in priority order: visible ones from the centre outward,
 * then one ahead in the pan direction (dir > 0 later, dir < 0 earlier, 0 both sides).
 */
export function wantedTiles(t0, span, level, fs, bins, duration, dir = 0) {
  const r = tileRange(t0, t0 + span, level, fs, bins, duration);
  if (!r) return [];
  const [i0, i1] = r;
  const ts = tileSeconds(level, fs, bins);
  const centre = clamp(Math.floor((t0 + span / 2) / ts), i0, i1);
  const out = [centre];
  for (let d = 1; out.length < i1 - i0 + 1; d++) {
    if (centre + d <= i1) out.push(centre + d);
    if (centre - d >= i0) out.push(centre - d);
  }
  const last = tileCount(level, fs, bins, duration) - 1;
  if (dir >= 0 && i1 + 1 <= last) out.push(i1 + 1);
  if (dir <= 0 && i0 - 1 >= 0) out.push(i0 - 1);
  return out;
}

/**
 * Pieces to draw for the time range of tile (level, index) from what is cached.
 * `get(level, index)` returns a parsed tile or null.
 * Prefers the exact tile, then complete finer coverage (up to 2 levels finer), then the nearest
 * coarser tile, then whatever finer tiles exist. Each piece is {tile, t0, t1} clipped to the range.
 */
export function coverPieces(get, level, index, fs, bins, maxLevel) {
  const ts = tileSeconds(level, fs, bins);
  const a = index * ts, b = a + ts;
  const exact = get(level, index);
  if (exact) return [{ tile: exact, t0: a, t1: b, level }];
  const partial = [];
  for (let d = 1; d <= 2 && level - d >= 0; d++) {
    const n = 1 << d, pieces = [];
    const tsF = tileSeconds(level - d, fs, bins);
    for (let k = 0; k < n; k++) {
      const j = index * n + k, t = get(level - d, j);
      if (t) pieces.push({ tile: t, t0: j * tsF, t1: (j + 1) * tsF, level: level - d });
    }
    if (pieces.length === n) return pieces;
    if (d === 1) partial.push(...pieces);
  }
  for (let L = level + 1; L <= maxLevel; L++) {
    const j = Math.floor(index / Math.pow(2, L - level));
    const t = get(L, j);
    if (t) return [{ tile: t, t0: a, t1: b, level: L }];
  }
  return partial;
}

/**
 * LRU tile cache with a bounded number of requests in flight. Requests that are no longer
 * wanted are aborted. `fetchTile(params, signal)` resolves to a parsed tile.
 */
export class TileStore {
  constructor({ fetchTile, max = 400, maxInFlight = 6, onLoad = () => {}, onError = () => {} }) {
    this.fetchTile = fetchTile;
    this.max = max;
    this.maxInFlight = maxInFlight;
    this.onLoad = onLoad;
    this.onError = onError;
    this.cache = new Map();      // key -> tile (Map order = LRU order, oldest first)
    this.inflight = new Map();   // key -> {controller, req}
    this.errors = new Map();     // key -> error
    this.wanted = [];            // [{key, params}] in priority order
  }

  static key(sig, level, index) { return `${sig}|${level}|${index}`; }

  /** Cached tile or null; marks it recently used. */
  get(sig, level, index) {
    const k = TileStore.key(sig, level, index);
    const t = this.cache.get(k);
    if (!t) return null;
    this.cache.delete(k); this.cache.set(k, t);
    return t;
  }
  has(sig, level, index) { return this.cache.has(TileStore.key(sig, level, index)); }
  isLoading(sig, level, index) { return this.inflight.has(TileStore.key(sig, level, index)); }
  error(sig, level, index) { return this.errors.get(TileStore.key(sig, level, index)) || null; }
  get inFlightCount() { return this.inflight.size; }

  /** Replace the wanted list. `reqs` = [{sig, level, index, params}] highest priority first. */
  want(reqs) {
    this.wanted = reqs.map((r) => ({ key: TileStore.key(r.sig, r.level, r.index), params: r.params }));
    const keep = new Set(this.wanted.map((w) => w.key));
    for (const [k, f] of this.inflight) {
      if (!keep.has(k)) { f.controller.abort(); this.inflight.delete(k); }
    }
    this.pump();
  }

  clearErrors() { this.errors.clear(); this.pump(); }

  pump() {
    for (const w of this.wanted) {
      if (this.inflight.size >= this.maxInFlight) break;
      if (this.cache.has(w.key) || this.inflight.has(w.key) || this.errors.has(w.key)) continue;
      this.start(w);
    }
  }

  start(w) {
    const controller = new AbortController();
    const entry = { controller };
    this.inflight.set(w.key, entry);
    Promise.resolve()
      .then(() => this.fetchTile(w.params, controller.signal))
      .then((tile) => {
        if (this.inflight.get(w.key) !== entry) return;   // aborted or replaced
        this.inflight.delete(w.key);
        this.put(w.key, tile);
        this.onLoad(w.key, tile);
        this.pump();
      }, (err) => {
        if (this.inflight.get(w.key) !== entry) return;
        this.inflight.delete(w.key);
        if (err && err.name === 'AbortError') { this.pump(); return; }
        this.errors.set(w.key, err);
        this.onError(w.key, err);
        this.pump();
      });
  }

  put(key, tile) {
    this.cache.delete(key);
    this.cache.set(key, tile);
    while (this.cache.size > this.max) this.cache.delete(this.cache.keys().next().value);
  }
}
