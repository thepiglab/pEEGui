// App controller: state, data loading, the render loop. DOM widgets live in ui.js / sections.js,
// canvas gestures in interact.js, drawing in plot.js.

import { createApi } from './api.js';
import { TileStore, chooseLevel, tileRange, wantedTiles, coverPieces, tileSeconds } from './tiles.js';
import { View } from './view.js';
import { computeLayout, xOf, tOf } from './layout.js';
import * as P from './plot.js';
import {
  assignColors, prepareTrack, laneHeight, itemsAt, stepItem, frameItem, colorKey, voteShares,
} from './annotations.js';
import { ModelRunner, runKey, gridWindows, tokenAt, tokenIndexIn, offsetFor } from './model.js';
import { channelSide, isEegKind, shortName } from './channels.js';
import { decodeState, encodeState } from './state.js';
import {
  clamp, easeOutCubic, formatHMS, formatClock, parseClock, rgba, throttle, stepSens, autoSens, SENS_DEFAULT,
} from './util.js';
import { buildShell } from './ui.js';
import { buildSections } from './sections.js';
import { bindCanvas } from './interact.js';
import { TrendStore, TREND_ROWS, trendChoice, encodeTrendChoice, trendRow, trendReadout } from './trends.js';
import { TREND_GAP, navT } from './layout.js';
import { PINNED, normConcept } from './predict.js';

const COMPACT_MQ = '(max-width: 700px)';
const DEFAULT_SPAN = 10;
const MAX_RUN_WINDOWS = 30;

const app = {
  api: createApi(''),
  st: decodeState(location.hash),
  datasets: [], ds: null,
  recItem: null, rec: null, recError: null, recLoading: false,
  montageId: '',
  ann: emptyAnn(), annLoading: false,
  models: [], model: null, ranAny: false,
  view: new View(),
  shown: null, pending: null, fadeFrom: null,
  baselines: new Map(),
  rowAnim: new Map(), laneAnim: new Map(),
  L: null, lastPieces: [], navHandle: null,
  cursor: { kind: null, x: null, t: null, y: null },
  hover: { row: -1, ann: null },
  navActive: false,
  compact: false,
  pal: null,
  errors: new Set(),
  lastFrame: 0,
  sel: null,                    // measurement selection {t0, t1, row} (s), shift-drag in the traces
  trendAnim: new Map(), trendHover: null, trendRetry: null, trendLabelX: 0,
};
window.__eegview = app;   // handy for debugging from the console

function emptyAnn() {
  return { tracks: [], notes: [], colors: new Map(), laneTracks: [], bandTracks: [], isOn: () => true, rowNames: [] };
}

// ---------------------------------------------------------------------------
// Tiles and model runs

app.store = new TileStore({
  fetchTile: (p, signal) => app.api.tile(p, signal),
  max: 400, maxInFlight: 6,
  onLoad: () => invalidate(),
  onError: (key, err) => {
    showError(err, () => { app.store.clearErrors(); invalidate(); }, 'tile');
    invalidate();
  },
});
app.runner = new ModelRunner({
  run: (p) => app.api.modelRun(p.ds, p.rec, p.model, p.t0),
  maxConcurrent: 6,
  onChange: () => { app.sections.refreshModelStatus(); invalidate(); },
});

app.trendStore = new TrendStore({
  fetch: (p, signal) => app.api.trends(p.ds, p.rec, p.epoch, p.e0, p.e1, signal),
  onUpdate: () => invalidate(),
});

// ---------------------------------------------------------------------------
// Render loop: one rAF, runs only while something changes. Timestamps, not frame counts.

let raf = 0;
function invalidate() {
  if (!raf) raf = requestAnimationFrame(frame);
}
app.invalidate = invalidate;

function frame(now) {
  raf = 0;
  if (!app.fontsReady) return;   // no canvas text until the faces are in (or 600 ms have passed)
  if (now - app.lastFrame > 250) { app.view.last = null; app.prevNow = 0; }   // resumed after idle: eased heights start from one frame
  app.lastFrame = now;
  const animating = render(now);
  if (animating) raf = requestAnimationFrame(frame);
}

function currentConfig() {
  const rec = app.rec;
  if (!rec || !app.ds) return null;
  const m = rec.montages.find((x) => x.id === app.montageId && x.available) ||
    rec.montages.find((x) => x.id === rec.default_montage) || rec.montages.find((x) => x.available);
  if (!m) return null;
  const st = app.st;
  return {
    recKey: `${app.ds.id}|${rec.id}`,
    sig: `${app.ds.id}|${rec.id}|${m.id}|${st.hp}|${st.lp}|${st.n}`,
    montage: m,
    hp: st.hp,
    params: { ds: app.ds.id, rec: rec.id, montage: m.id, hp: st.hp, lp: st.lp, notch: st.n },
  };
}

function easeMap(map, targets, dt, tau = 90) {
  const a = 1 - Math.exp(-dt / tau);
  let moving = false;
  for (const [k, target] of targets) {
    const cur = map.has(k) ? map.get(k) : target;
    let next = cur + (target - cur) * a;
    if (Math.abs(next - target) < 0.004 * Math.max(1, Math.abs(target))) next = target; else moving = true;
    map.set(k, next);
  }
  for (const k of [...map.keys()]) if (!targets.has(k)) map.delete(k);
  return moving;
}

function render(now) {
  const canvas = app.ui.canvas;
  const ctx = canvas.getContext('2d');
  const cssW = canvas.clientWidth, cssH = canvas.clientHeight;
  if (!cssW || !cssH) return false;
  const dpr = window.devicePixelRatio || 1;
  const devW = Math.round(cssW * dpr), devH = Math.round(cssH * dpr);
  if (canvas.width !== devW || canvas.height !== devH) { canvas.width = devW; canvas.height = devH; }
  const pal = app.pal;
  const dt = app.prevNow ? clamp(now - app.prevNow, 0, 1000) : 16;
  app.prevNow = now;
  let animating = false;

  if (app.view.step(now)) animating = true;
  if (app.view.moving) animating = true;
  const v = app.view.disp;

  // Which trace configuration is shown, which is pending.
  const want = currentConfig();
  if (want && (!app.shown || app.shown.recKey !== want.recKey)) { app.shown = want; app.pending = null; app.fadeFrom = null; }
  else if (want && app.shown.sig !== want.sig) {
    if (!app.pending || app.pending.sig !== want.sig) app.pending = { ...want, since: now };
  } else if (want && app.pending) app.pending = null;
  if (!want) { app.shown = null; app.pending = null; }
  const shown = app.shown;

  // Rows (eased weights) and lanes (eased heights).
  const chans = shown ? shown.montage.channels : [];
  const hidden = new Set(app.st.hide);
  const rowTargets = new Map(chans.map((c) => [c.name, hidden.has(c.name) ? 0 : 1]));
  if (easeMap(app.rowAnim, rowTargets, dt)) animating = true;
  const laneTargets = new Map();
  for (const tr of app.ann.tracks) laneTargets.set('ann:' + tr.id, app.ann.laneTracks.includes(tr) ? laneHeight(tr, app.compact) : 0);
  if (app.model && app.rec && modelLaneOn()) laneTargets.set('model', 16);
  else if (app.laneAnim.has('model')) laneTargets.set('model', 0);
  // Model lanes (predictions): a header row, then one lane per head shown, under the annotation lanes.
  const predLanes = app.pred && app.rec ? app.pred.laneTargets() : [];
  predOrder = new Map(predLanes.map(([id], i) => [id, i]));
  for (const [id, hgt] of predLanes) laneTargets.set(id, hgt);
  for (const k of app.laneAnim.keys()) if (k.startsWith('pred') && !laneTargets.has(k)) laneTargets.set(k, 0);
  if (easeMap(app.laneAnim, laneTargets, dt)) animating = true;
  const lanes = [];
  for (const [id, hgt] of app.laneAnim) if (hgt > 0.5) lanes.push({ id, h: hgt });
  lanes.sort((a, b) => laneOrder(a.id) - laneOrder(b.id));

  // Trend strip rows (eased heights), above the navigator; prediction rows first.
  const tOn = trendsShown();
  const tch = trendChoice(app.st.tr);
  const predRows = app.pred && app.rec && !app.compact && tch.on ? app.pred.stripTargets() : [];
  const predFull = new Map(predRows.map(([id, hgt]) => [id, hgt + TREND_GAP]));
  const trendTargets = new Map(TREND_ROWS.map((r) => [r.id, tOn && tch.rows.has(r.id) ? r.h + TREND_GAP : 0]));
  for (const [id, full] of predFull) trendTargets.set(id, full);
  for (const k of app.trendAnim.keys()) if (k.startsWith('pred:') && !trendTargets.has(k)) trendTargets.set(k, 0);
  if (app.compact) app.trendAnim.clear();   // phone width: no strip, not even closing
  if (easeMap(app.trendAnim, trendTargets, dt)) animating = true;
  const predIds = [...app.trendAnim.keys()].filter((k) => k.startsWith('pred:') && app.trendAnim.get(k) > 0.5)
    .sort((a, b) => (predOrder.get(a) ?? 99) - (predOrder.get(b) ?? 99));
  const trendRows = [
    ...predIds.map((id) => ({ id, h: app.trendAnim.get(id), full: predFull.get(id) || app.trendAnim.get(id) })),
    ...TREND_ROWS.filter((r) => (app.trendAnim.get(r.id) || 0) > 0.5).map((r) => ({ id: r.id, h: app.trendAnim.get(r.id), full: r.h + TREND_GAP })),
  ];

  const L = computeLayout({
    trendRows,
    width: cssW, height: cssH, dpr, compact: app.compact,
    gutterW: gutterWidth(ctx, chans, [
      ...app.ann.laneTracks.map((t) => t.name), ...(modelLaneOn() && app.model ? ['Model'] : []),
      ...(tOn ? TREND_ROWS.filter((r) => tch.rows.has(r.id)).map((r) => r.label) : []),
    ], app.pred && app.rec ? app.pred.laneNames() : []),
    rowWeights: chans.map((c) => app.rowAnim.get(c.name) ?? 1), lanes,
    rowGroups: chans.map((c) => (c.group == null ? 0 : c.group)),
  });
  app.L = L;
  const rowNames = chans.map((c) => c.name);
  app.ann.rowNames = rowNames;

  P.beginFrame(ctx, L, pal);
  const rec = app.rec;
  const duration = rec ? rec.duration_s : 0;

  // --- Tiles
  let pieces = [], gaps = [], level = 0;
  if (rec && shown) {
    const fs = rec.fs, bins = rec.tile_bins;
    level = chooseLevel(v.span, fs, L.plot.w, dpr, rec.max_level);
    const target = app.pending || shown;
    const idx = wantedTiles(v.t0, v.span, level, fs, bins, duration, app.view.dir);
    app.store.want(idx.map((i) => ({ sig: target.sig, level, index: i, params: { ...target.params, level, index: i } })));
    const cov = coverage(shown, level, v);
    pieces = cov.pieces; gaps = cov.gaps;
    // Switch to the pending configuration once its visible tiles are all there (or failed).
    if (app.pending) {
      const pc = coverage(app.pending, level, v);
      if (pc.complete || pc.failed) {
        app.fadeFrom = { cfg: shown, start: now };
        app.shown = app.pending; app.pending = null;
        animating = true;
        return render(now);   // redraw at once with the new configuration
      }
      animating = true;
    }
  }
  app.lastPieces = pieces;
  app.lastLevel = level;

  // Ruler and grid.
  if (rec) P.drawRuler(ctx, L, v, pal);

  // Annotation bands beneath the traces.
  if (rec) P.drawBands(ctx, L, v, pal, app.ann);
  if (rec && app.sel) P.drawSelectionBand(ctx, L, v, pal, app.sel);
  // The hovered (or pinned) model window, banded through the traces.
  const pscene = rec && app.pred ? app.pred.scene(now) : null;
  app.pscene = pscene;
  const hwin = pscene ? app.pred.hoverWindow() : null;
  if (hwin) P.drawWindowBand(ctx, L, v, pal, hwin.t0, hwin.t1);

  // Model overlay inside rows (token lines, cut ticks, heat strips).
  const mscene = rec && app.model ? modelScene(now, rowNames) : null;
  if (mscene) P.drawModelInRows(ctx, L, v, pal, mscene);

  // Traces.
  if (rec && shown) {
    const gains = rowGains(L, shown, null, app.hover.row);
    let alpha = 1;
    if (app.pending) alpha = 1 - 0.6 * easeOutCubic(clamp((now - app.pending.since) / 220, 0, 1));
    if (app.fadeFrom) {
      const f = clamp((now - app.fadeFrom.start) / 240, 0, 1);
      const old = app.fadeFrom.cfg;
      const oc = coverage(old, level, v);
      const byName = new Map(old.montage.channels.map((c, i) => [c.name, i]));
      const oldGains = rowGains(L, old, chans);
      P.drawTraceLayer(ctx, L, v, pal, oldGains, {
        alpha: 0.4 * (1 - f), pieces: oc.pieces, chanOf: chans.map((c) => byName.get(c.name) ?? -1),
      });
      alpha = 0.4 + 0.6 * easeOutCubic(f);
      if (f >= 1) app.fadeFrom = null; else animating = true;
    }
    P.drawTraceLayer(ctx, L, v, pal, gains, { alpha, pieces, chanOf: chans.map((c, i) => i) });
    if (gaps.length) {
      const failed = gaps.filter((g) => !g.failed);
      if (failed.length) {
        P.drawSkeleton(ctx, L, pal, failed.map((g) => [xOf(L, v, g.t0), xOf(L, v, g.t1)]), now);
        animating = true;
      }
    }
  } else if (!app.recError && (app.recLoading || !rec)) {
    P.drawSkeleton(ctx, L, pal, [[L.plot.x0, L.plot.x1]], now, app.compact ? 8 : 12);
    animating = true;
  }

  P.drawFrame(ctx, L, pal);
  if (rec && app.sel) P.drawSelection(ctx, L, v, pal, app.sel, selectionText());
  if (rec) P.drawAnnotationLanes(ctx, L, v, pal, app.ann, app.hover.ann);
  if (pscene && P.drawPredictionLanes(ctx, L, v, pal, pscene)) animating = true;
  if (mscene) { P.drawModelLane(ctx, L, v, pal, mscene); if (app.runner.busy) animating = true; }

  // Gutter labels and the scale bar.
  if (shown) {
    const labels = chans.map((c) => ({ name: shortName(c.name), color: P.sideColor(pal, channelSide(c.name), c.kind) }));
    P.drawGutter(ctx, L, pal, labels, { hoverRow: app.hover.row });
    if (rec && chans.some((c) => isEegKind(c.kind))) P.drawScaleBar(ctx, L, v, pal, { pxPerUv: L.rowH / app.st.sens, neg: app.st.neg });
  }

  if (rec) app.navHandle = P.drawNavigator(ctx, L, v, pal, duration, app.ann, { active: app.navActive, activity: navActivity(shown, now) });
  if (rec && L.trends.rows.length && renderTrends(ctx, L, v, pal, duration, now, tOn)) animating = true;
  else if (!L.trends.rows.length) { app.trendRetry = null; app.trendLabelX = 0; }

  // Cursor: hairline and chip.
  const ct = cursorTime();
  if (rec && ct != null && ct >= 0 && ct <= duration) P.drawCursor(ctx, L, v, pal, ct, cursorText(ct));
  // A short message in place of the chip (".", "," at the end of what has been read).
  if (rec && app.flash && now < app.flash.until) {
    P.drawChip(ctx, L, pal, (L.plot.x0 + L.plot.x1) / 2, L.traces.y0 + 2, app.flash.text, L.plot.x0, L.plot.x1, { style: 'soft', centre: true });
    animating = true;
  } else if (app.flash) app.flash = null;

  // State in the URL, and follow-view model runs.
  if (rec) {
    const tv = app.view.target;
    if (app.st.t !== tv.t0 || app.st.s !== tv.span) { app.st.t = tv.t0; app.st.s = tv.span; saveHash(); }
    app.sections.setSpanActive(tv.span, duration);
  }
  if (app.model && app.st.mf && !app.view.moving) followRun();
  if (app.sections.measuresFrame) app.sections.measuresFrame();   // the Measures tab follows the view
  if (app.sections.predictFrame) app.sections.predictFrame();     // the Model tab follows the cursor and the view
  return animating;
}

/**
 * The label gutter is as wide as its longest channel name needs (within limits), so names are not cut short on
 * a phone and short names do not leave a wide empty margin on a desktop. Measured once per set of names.
 */
let gutterMemo = { key: '', w: 0 };
function gutterWidth(ctx, chans, names = [], marked = []) {
  const compact = app.compact;
  const key = `${compact}|${P.fontKey()}|${chans.map((c) => c.name).join('\u0001')}|${names.join('\u0001')}|${marked.join('\u0001')}`;
  if (gutterMemo.key === key) return gutterMemo.w;
  ctx.save();
  ctx.font = P.font(compact ? 9.5 : 12, 400);
  let w = 0;
  for (const c of chans) w = Math.max(w, ctx.measureText(shortName(c.name)).width);
  const pad = compact ? 10 : 22;
  w += pad;
  // Lane and trend row names share the gutter (11 px, 10 px from its edge): on the desktop it fits them too.
  if (!compact) {
    ctx.font = P.font(11, 400);
    for (const nm of names) w = Math.max(w, ctx.measureText(nm).width + 16);
    for (const nm of marked) w = Math.max(w, ctx.measureText(nm).width + 16 + P.MARK_W);   // names behind the model's mark
  }
  ctx.restore();
  const [lo, hi] = compact ? [40, 68] : [60, 120];
  gutterMemo = { key, w: clamp(Math.ceil(w), lo, hi + (marked.length && !compact ? P.MARK_W : 0)) };
  return gutterMemo.w;
}

let predOrder = new Map();
function laneOrder(id) {
  if (id === 'model') return 2000;
  if (id === 'pred') return 1000;
  if (id.startsWith('pred:')) return 1001 + (predOrder.get(id) ?? 50);
  const i = app.ann.tracks.findIndex((t) => 'ann:' + t.id === id);
  return i < 0 ? 999 : i;
}

/** Pieces covering the view for a configuration, plus uncovered gaps. */
function coverage(cfg, level, v) {
  const rec = app.rec;
  const fs = rec.fs, bins = rec.tile_bins;
  const r = tileRange(v.t0, v.t0 + v.span, level, fs, bins, rec.duration_s);
  const out = { pieces: [], gaps: [], complete: true, failed: false };
  if (!r) return out;
  const get = (L, I) => app.store.get(cfg.sig, L, I);
  const ts = tileSeconds(level, fs, bins);
  for (let i = r[0]; i <= r[1]; i++) {
    const ps = coverPieces(get, level, i, fs, bins, rec.max_level);
    const exact = ps.length && ps[0].level === level;
    if (!ps.length) {
      out.complete = false;
      const err = app.store.error(cfg.sig, level, i);
      if (err) out.failed = true;
      out.gaps.push({ t0: i * ts, t1: Math.min(rec.duration_s, (i + 1) * ts), failed: !!err });
    } else if (!exact && cfg === app.pending) out.complete = false;
    out.pieces.push(...ps);
  }
  if (cfg.hp === 0 && out.pieces.length && !app.baselines.has(cfg.sig)) app.baselines.set(cfg.sig, medians(out.pieces[0].tile));
  return out;
}

function medians(tile) {
  const out = new Float32Array(tile.channels);
  const step = tile.minmax ? 2 : 1;
  for (let c = 0; c < tile.channels; c++) {
    const vals = [];
    for (let i = 0; i < tile.validBins; i++) {
      const o = (c * tile.bins + i) * step;
      const val = tile.minmax ? (tile.data[o] + tile.data[o + 1]) / 2 : tile.data[o];
      if (val === val) vals.push(val);
    }
    vals.sort((a, b) => a - b);
    out[c] = vals.length ? vals[vals.length >> 1] : 0;
  }
  return out;
}

/** Per-row gain (px per unit, signed for polarity) and baseline for a configuration. */
function rowGains(L, cfg, displayChans = null, hoverRow = -1) {
  const sens = app.st.sens, mult = sens / SENS_DEFAULT;
  const sign = app.st.neg ? -1 : 1;
  const chans = cfg.montage.channels;
  const base = cfg.hp === 0 ? app.baselines.get(cfg.sig) : null;
  const byName = displayChans ? new Map(chans.map((c, i) => [c.name, i])) : null;
  const list = displayChans || chans;
  return list.map((c, r) => {
    const ci = byName ? byName.get(c.name) : r;
    const ch = ci != null ? chans[ci] : c;
    const h = L.rows[r] ? L.rows[r].h : 0;
    const units = isEegKind(ch.kind) ? sens : 3 * (ch.scale > 0 ? ch.scale : 50) * mult;
    const hov = r === hoverRow || !!(app.headRows && app.headRows.has(r));   // headRows: an electrode hovered on the head
    return {
      gain: sign * h / units, base: base && ci != null ? base[ci] : 0,
      color: hov ? app.pal.accent : P.sideColor(app.pal, channelSide(ch.name), ch.kind), width: hov ? 1.35 : 1,
    };
  });
}

// ---------------------------------------------------------------------------
// Model

function modelLaneOn() {
  return app.st.mw || app.st.mt || app.ranAny;
}

function modelScene(now, rowNames) {
  const m = app.model;
  if (!modelLaneOn()) return null;
  return {
    model: m, offset: app.st.mo || 0, duration: app.rec.duration_s,
    showWindows: app.st.mw, showTokens: app.st.mt, showP: app.st.mp,
    runFor: (k) => app.runner.get(runKey(m.id, app.ds.id, app.rec.id, (app.st.mo || 0) + k * m.window_s)),
    ramp: app.ramp, rowNames, now,
  };
}

function windowsInView() {
  const m = app.model, v = app.view.target;
  return gridWindows(v.t0, v.t0 + v.span, m.window_s, app.st.mo || 0, app.rec.duration_s).filter((w) => w.full);
}

app.runView = function runView() {
  if (!app.model || !app.rec || !app.model.weights) return;
  let wins = windowsInView();
  const c = app.view.target.t0 + app.view.target.span / 2;
  wins.sort((a, b) => Math.abs((a.start + a.end) / 2 - c) - Math.abs((b.start + b.end) / 2 - c));
  app.tooManyWindows = wins.length > MAX_RUN_WINDOWS ? wins.length : 0;
  wins = wins.slice(0, MAX_RUN_WINDOWS);
  runWindows(wins);
};
function runWindows(wins) {
  const m = app.model;
  app.ranAny = true;
  app.runner.request(wins.map((w) => ({
    key: runKey(m.id, app.ds.id, app.rec.id, w.start),
    params: { ds: app.ds.id, rec: app.rec.id, model: m.id, t0: +w.start.toFixed(6) },
  })));
  app.sections.refreshModelStatus();
  invalidate();
}
app.runWindow = (w) => { if (app.model && app.model.weights && w.end <= app.rec.duration_s + 1e-6) runWindows([w]); };

let lastFollowKey = '';
function followRun() {
  if (!app.model.weights) return;
  const wins = windowsInView();
  const key = `${app.model.id}|${app.rec.id}|${app.st.mo}|${wins.map((w) => w.k).join(',')}`;
  if (key === lastFollowKey) return;
  lastFollowKey = key;
  app.runView();
}

app.anchorAtCursor = () => {
  const t = cursorTime();
  if (t == null || !app.model) return;
  app.st.mo = offsetFor(t, app.model.window_s);
  saveHash(); app.sections.refreshModel(); invalidate();
};
app.resetOffset = () => { app.st.mo = 0; saveHash(); app.sections.refreshModel(); invalidate(); };

app.setModel = (id) => {
  app.model = app.models.find((m) => m.id === id) || null;
  app.st.model = app.model ? app.model.id : '';
  lastFollowKey = '';
  saveHash(); app.sections.refreshModel(); invalidate();
};
app.setModelFlag = (k, val) => {
  app.st[k] = !!val;
  if (k === 'mf') lastFollowKey = '';
  saveHash(); app.sections.refreshModel(); invalidate();
};

// ---------------------------------------------------------------------------
// Cursor readout

function cursorTime() {
  const c = app.cursor;
  if (c.kind === 'mouse' && c.x != null && app.L) return tOf(app.L, app.view.disp, c.x);
  if (c.kind === 'touch' && c.t != null) return c.t;
  return null;
}
app.cursorTime = cursorTime;

/** The cursor chip: time (and clock time), channel and value, annotations, token. Parts joined by " · ". */
function cursorText(t) {
  const L = app.L, v = app.view.disp;
  const dec = v.span < 2 ? 2 : v.span < 60 ? 1 : 0;
  const parts = [formatHMS(t, dec)];
  const clock0 = parseClock(app.rec.start);
  let row = -1;
  if (app.cursor.y != null) {
    for (let i = 0; i < L.rows.length; i++) if (L.rows[i].h > 0 && app.cursor.y >= L.rows[i].y0 && app.cursor.y < L.rows[i].y1) { row = i; break; }
  }
  const chans = app.shown ? app.shown.montage.channels : [];
  if (row >= 0 && chans[row]) {
    const ch = chans[row];
    const val = P.valueAt(app.lastPieces, row, t);
    const unit = ch.unit === 'uV' || !ch.unit ? '\u00b5V' : ch.unit;
    let vs = '';
    if (val && val.value != null) vs = `${fmtVal(val.value)} ${unit}`;
    else if (val) vs = `${fmtVal(val.min)}\u2026${fmtVal(val.max)} ${unit}`;
    parts.push(shortName(ch.name) + (vs ? ` \u00b7 ${vs}` : ''));
  }
  const tol = (4 / L.plot.w) * v.span;
  const labels = [];
  const compared = app.pred ? app.pred.comparedTracks(t) : new Set();   // said once, as "expert ..." in the model part
  for (const tr of app.ann.laneTracks) {
    if (compared.has(tr)) continue;
    for (const it of itemsAt(tr, t, tol)) {
      if (!app.ann.isOn(tr, it.label)) continue;
      if (tr.kind === 'votes') labels.push(voteShares(tr, it).map((s) => `${s.label} ${s.count}`).join(' '));
      else labels.push(it.label + (it.channel ? ` (${it.channel})` : ''));
      if (labels.length >= 3) break;
    }
  }
  parts.push(...labels);
  if (app.pred) parts.push(...app.pred.cursorPart(t));
  if (app.model && modelLaneOn()) {
    const off = app.st.mo || 0;
    const tk = tokenAt(t, app.model, off, app.rec.duration_s);
    if (tk) {
      const e = app.runner.get(runKey(app.model.id, app.ds.id, app.rec.id, off + tk.k * app.model.window_s));
      let tok = app.model.token_edges_s ? `token ${tk.j}` : '';
      if (e && e.status === 'ok' && row >= 0) {
        const run = e.result;
        const map = P.runRowMap(run, app.ann.rowNames);
        const rr = map[row];
        const rrow = rr >= 0 ? run.rows[rr] : rr === P.SHARED ? run.rows[0] : null;
        if (rrow && rrow.edges_s) tok = `token ${tokenIndexIn(rrow.edges_s, tk.local)}`;
      }
      parts.push(`window ${tk.k}${tok ? ' ' + tok : ''}`);
    }
  }
  if (clock0 != null && !app.compact) parts.push(formatClock(clock0, t, Math.min(dec, 1)));
  return parts.join(' \u00b7 ');
}

// ---------------------------------------------------------------------------
// Navigator activity: from the recording's top-level tile when it is cached; fetched for local datasets or
// recordings under two hours, once the first screen has drawn.

const activityCache = new Map();   // sig -> Float32Array | null
let navFetch = null;
function navActivity(cfg, now) {
  if (!cfg || !app.rec) return null;
  const rec = app.rec, L = rec.max_level;
  if (activityCache.has(cfg.sig)) return activityCache.get(cfg.sig);
  const tile = app.store.get(cfg.sig, L, 0);
  if (tile) {
    const act = P.activityFromTile(tile, cfg.montage.channels.map((c) => isEegKind(c.kind)));
    activityCache.set(cfg.sig, act);
    return act;
  }
  const allowed = (app.ds && app.ds.where === 'local') || rec.duration_s < 7200;
  if (allowed && app.lastPieces.length && (!navFetch || navFetch.sig !== cfg.sig)) {
    const sig = cfg.sig;
    navFetch = { sig };
    app.api.tile({ ...cfg.params, level: L, index: 0 }).then((t) => {
      app.store.put(`${sig}|${L}|0`, t);
      invalidate();
    }, () => { activityCache.set(sig, null); });
  }
  return null;
}

// ---------------------------------------------------------------------------
// Trend strip (trends.js fetches, plot.js draws) and the measurement selection

function trendsAvailability() {
  const rec = app.rec;
  if (!rec) return { ok: false, why: '' };
  const m = rec.measures;
  if (!m) return { ok: false, why: 'This viewer service does not compute trends.' };
  return { ok: !!m.available, why: m.why || '' };
}
app.trendsAvailability = trendsAvailability;
app.trendChoice = () => trendChoice(app.st.tr);
app.trendTip = (id) => { const r = trendRow(id); return r ? `${r.name}: ${r.tip}` : ''; };

/** The strip is drawn on a desktop-width window when the recording has trends and the reader has it on. */
function trendsShown() {
  return !!app.rec && !app.compact && trendsAvailability().ok && trendChoice(app.st.tr).on;
}

/** Strip on or off ({on}), or one row ({row, value}); kept in the hash. Hiding the strip cancels its requests. */
app.setTrends = ({ on = null, row = null, value = false } = {}) => {
  const ch = trendChoice(app.st.tr);
  let isOn = ch.on;
  const rows = new Set(ch.rows);
  if (row) { if (value) { rows.add(row); isOn = true; } else rows.delete(row); }
  if (on != null) {
    isOn = !!on;
    if (isOn && !rows.size) for (const r of TREND_ROWS) if (r.def) rows.add(r.id);
  }
  if (!rows.size) isOn = false;
  app.st.tr = encodeTrendChoice(isOn, rows);
  if (!isOn) app.trendStore.cancel();
  saveHash();
  app.sections.refreshTrends && app.sections.refreshTrends();
  invalidate();
};

const makeCanvas = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };

/** Recorded channels (the 'raw' montage, else the largest), for the trend request size. */
function recordedChannels() {
  const ms = app.rec.montages || [];
  const raw = ms.find((m) => m.id === 'raw');
  return raw ? raw.channels.length : ms.reduce((n, m) => Math.max(n, m.channels.length), 0);
}

function renderTrends(ctx, L, v, pal, duration, now, on) {
  const store = app.trendStore;
  let set;
  if (on) {
    const tc = app.view.target.t0 + app.view.target.span / 2;
    set = store.open(app.ds.id, app.rec.id, duration, app.rec.fs, recordedChannels(), tc);
    store.setView(tc);
  } else set = store.cur;   // closing: keep drawing while the rows ease away
  const message = set && set.unavailable ? { text: `Trends unavailable \u00b7 ${set.unavailable}`, retry: false }
    : set && set.error ? { text: 'Trends unavailable', retry: true } : null;
  const hover = app.trendHover;
  const r = P.drawTrends(ctx, L, v, pal, duration, { set, now, hover, page: app.navHandle, makeCanvas, message, pred: app.pscene });
  app.trendRetry = r.retry;
  app.trendLabelX = r.labelX;
  if (hover && hover.x >= L.trends.x0 && hover.x <= L.trends.x1) {
    const t = clamp(navT(L, duration, hover.x), 0, duration);
    const parts = [formatHMS(t, 0)];
    if (P.isPredRow(hover.id)) parts.push(...app.pred.stripChip(t));
    else if (set) parts.push(...trendReadout(set, Math.min(set.n - 1, Math.floor(t / set.epoch)), hover.id, hover.fy));
    P.drawChip(ctx, L, pal, hover.x, L.trends.y0 - P.chipHeight(L) - 6, parts.join(' \u00b7 '), L.trends.x0, L.trends.x1);
  }
  return r.animating;
}

/** The selection's readout, with the peak-to-peak of the row the drag started on from the tiles on screen. */
function selectionText() {
  const sel = app.sel;
  if (!sel) return '';
  const chans = app.shown ? app.shown.montage.channels : [];
  const ch = sel.row != null ? chans[sel.row] : null;
  let p2p = null;
  if (ch) {
    const val = P.peakToPeak(app.lastPieces, sel.row, sel.t0, sel.t1);
    if (val != null) p2p = { value: val, unit: ch.unit === 'uV' || !ch.unit ? '\u00b5V' : ch.unit, name: shortName(ch.name) };
  }
  return P.formatSelection(sel.t1 - sel.t0, p2p);
}

function fmtVal(x) {
  const a = Math.abs(x);
  return (a >= 100 ? x.toFixed(0) : a >= 10 ? x.toFixed(1) : x.toFixed(2)).replace('-', '−');
}

// ---------------------------------------------------------------------------
// URL hash

const writeHash = throttle(() => {
  if (app.pred) app.pred.toHash(app.st);
  const h = encodeState(app.st);
  if (('#' + h) !== location.hash && !(h === '' && location.hash === '')) {
    history.replaceState(null, '', h ? '#' + h : location.pathname + location.search);
  }
}, 300);
function saveHash() { writeHash(); }
app.saveHash = saveHash;

// ---------------------------------------------------------------------------
// Errors

function showError(err, retry, scope = 'general') {
  if (!err || err.name === 'AbortError') return;
  const ui = app.ui;
  ui.bannerText.textContent = err.message || String(err);
  ui.banner.classList.add('on');
  ui.banner.setAttribute('aria-hidden', 'false');
  ui.banner.dataset.scope = scope;
  ui.bannerRetry.style.display = retry ? '' : 'none';
  ui.bannerRetry.onclick = () => { hideError(); retry && retry(); };
}
function hideError() {
  app.ui.banner.classList.remove('on');
  app.ui.banner.setAttribute('aria-hidden', 'true');
}
app.showError = showError;
app.hideError = hideError;

// ---------------------------------------------------------------------------
// Data loading

async function loadDatasets() {
  try {
    const r = await app.api.datasets();
    app.datasets = r.datasets || [];
  } catch (e) {
    showError(e, () => boot());
    app.datasets = [];
  }
  app.sections.refreshDatasets();
}

async function loadModels() {
  try {
    const r = await app.api.models();
    app.models = r.models || [];
  } catch (e) {
    app.models = [];
    app.modelsError = e;
  }
  app.model = app.models.find((m) => m.id === app.st.model) || app.models[0] || null;
  app.sections.refreshModel();
}

let recCtl = null;
app.openDataset = async function openDataset(id, { openFirst = false } = {}) {
  const ds = app.datasets.find((d) => d.id === id);
  if (!ds || ds.status === 'offline') return;
  const changed = !app.ds || app.ds.id !== id;
  if (changed) {
    // The open recording belongs to the previous dataset: drop it now, so nothing asks the new dataset for it.
    if (recCtl) recCtl.abort();
    app.rec = null; app.recItem = null; app.shown = null; app.pending = null; app.fadeFrom = null;
    app.ann = emptyAnn();
  }
  app.ds = ds;
  app.st.ds = id;
  app.sections.refreshDatasets();
  if (changed || openFirst) {
    await app.sections.resetRecordings();
    if (openFirst) {
      const first = app.sections.firstRecording();
      if (first) app.openRecording(first);
    }
  }
  saveHash();
};

app.openRecording = async function openRecording(item, { restore = false } = {}) {
  if (!app.ds) return;
  if (recCtl) recCtl.abort();
  const ctl = recCtl = new AbortController();
  const ds = app.ds.id;
  app.recItem = item;
  app.rec = null; app.recError = null; app.recLoading = true;
  app.ann = emptyAnn(); app.shown = null; app.pending = null; app.fadeFrom = null;
  app.cursor = { kind: null, x: null, t: null, y: null };
  app.sel = null; app.trendHover = null;
  app.trendStore.close();
  if (app.pred) app.pred.onRecording();
  app.st.rec = item.id;
  app.sections.setRecordingTitle();
  app.sections.setActiveRecording(item.id);
  app.sections.refreshAnnotations(true);
  hideError();
  invalidate();
  let info;
  try {
    info = await app.api.recording(ds, item.id, ctl.signal);
  } catch (e) {
    if (e.name === 'AbortError') return;
    app.recLoading = false; app.recError = e;
    showError(e, () => app.openRecording(item, { restore }));
    app.sections.setEmpty(`Could not open ${item.name || item.id}.`);
    invalidate();
    return;
  }
  if (ctl.signal.aborted) return;
  app.recLoading = false;
  app.rec = info;
  app.sections.setEmpty('');
  app.view.setDuration(info.duration_s);
  const st = app.st;
  // Where to open: the position a link asked for (kept aside in app.wanted, because the page that was showing
  // keeps writing its own position into the state until this recording has loaded), else the start.
  const want = restore ? (app.wanted || { t: st.t, s: st.s }) : null;
  app.wanted = null;
  if (want && want.t != null && want.s != null) app.view.set(want.t, want.s, 'none');
  else app.view.set(0, Math.min(DEFAULT_SPAN, info.duration_s), 'none');
  const ok = (id) => info.montages.some((m) => m.id === id && m.available);
  app.montageId = restore && st.m && ok(st.m) ? st.m : (ok(info.default_montage) ? info.default_montage : (info.montages.find((m) => m.available) || {}).id || '');
  st.m = app.montageId;
  if (!st.sensSet) {   // no sensitivity chosen: start where this recording's EEG is readable
    const m = info.montages.find((x) => x.id === app.montageId);
    st.sens = autoSens(((m && m.channels) || []).filter((c) => isEegKind(c.kind)).map((c) => c.scale));
  }
  app.rowAnim.clear();
  app.sections.setRecordingTitle();
  app.sections.refreshDisplay();
  app.sections.refreshChannels();
  app.sections.refreshModel();
  app.sections.refreshTrends && app.sections.refreshTrends();
  saveHash();
  invalidate();
  loadAnnotations(ds, info.id, ctl.signal);
  if (app.pred) app.pred.afterOpen();
};

async function loadAnnotations(ds, rec, signal) {
  app.annLoading = true;
  try { return await loadAnnotationsImpl(ds, rec, signal); } finally { app.sections.refreshPredict && app.sections.refreshPredict(); }
}
async function loadAnnotationsImpl(ds, rec, signal) {
  app.annLoading = true;
  let r;
  try {
    r = await app.api.annotations(ds, rec, signal);
  } catch (e) {
    if (e.name === 'AbortError') return;
    app.annLoading = false;
    app.annError = e;
    app.sections.refreshAnnotations();
    return;
  }
  app.annLoading = false; app.annError = null;
  const tracks = (r.tracks || []).map((t) => prepareTrack({ ...t, labels: t.labels || [], items: (t.items || []).slice() }));
  app.ann.tracks = tracks;
  app.ann.notes = r.notes || [];
  applyAnnotationColors();
  applyTrackVisibility();
  app.sections.refreshAnnotations();
  invalidate();
}

function applyAnnotationColors() {
  // Concepts the models also name (seizure, LPD, ...) keep one colour in the expert's lanes and the model's.
  app.ann.colors = assignColors(app.ann.tracks, app.pal.annot, app.pal.stage, PINNED, normConcept);
}

/** Lane / on-traces / per-label switches from the state. Default: on traces for all kinds but stages. */
function applyTrackVisibility() {
  const st = app.st;
  const a = app.ann;
  const lanesOff = new Set(st.lanesOff);
  a.laneTracks = a.tracks.filter((t) => !lanesOff.has(t.id) && t.items.length);
  // One switch per track (the eye): lane and bands together; stages, and tracks marked bands: false (a label of
  // the whole recording), draw a lane only.
  a.bandTracks = a.laneTracks.filter((t) => t.kind !== 'stages' && (st.onTraces ? st.onTraces.includes(t.id) : t.bands !== false));
  const off = new Set(st.labelsOff);
  a.isOn = (tr, label) => !off.has(`${tr.id}:${label}`);
}
app.applyTrackVisibility = () => { applyTrackVisibility(); saveHash(); invalidate(); };

// ---------------------------------------------------------------------------
// Actions used by the UI and the keyboard

app.setMontage = (id) => { app.montageId = id; app.st.m = id; saveHash(); app.sections.refreshChannels(); app.sections.refreshDisplay(); if (app.pred) app.pred.onDisplayChange(); invalidate(); };
app.setFilter = (k, val) => { app.st[k] = +val; saveHash(); app.sections.refreshDisplay(); if (app.pred) app.pred.onDisplayChange(); invalidate(); };
/** A short message where the cursor chip goes, for a moment. */
app.flashChip = (text, ms = 1800) => { app.flash = { text, until: performance.now() + ms }; invalidate(); };
app.setSens = (val) => { app.st.sens = val; app.st.sensSet = true; saveHash(); app.sections.refreshDisplay(); invalidate(); };
app.stepSens = (dir) => app.setSens(stepSens(app.st.sens, dir));
app.setPolarity = (neg) => { app.st.neg = !!neg; saveHash(); app.sections.refreshDisplay(); invalidate(); };

app.setSpan = (span) => {
  if (!app.rec) return;
  const v = app.view.tween ? app.view.tween.to : app.view.target;
  const s = span === 'all' ? app.rec.duration_s : Math.min(span, app.rec.duration_s);
  const c = v.t0 + v.span / 2;
  app.view.set(c - s / 2, s, 'tween', { ms: 420 });
  invalidate();
};
app.fit = () => app.setSpan('all');
app.page = (dir) => {
  if (!app.rec) return;
  const v = app.view.tween ? app.view.tween.to : app.view.target;
  app.view.set(v.t0 + dir * 0.8 * v.span, v.span, 'tween', { ms: 340 });
  invalidate();
};
app.zoomCentre = (factor) => {
  if (!app.rec) return;
  const v = app.view.tween ? app.view.tween.to : app.view.target;
  const c = v.t0 + v.span / 2;
  app.view.zoomAbout(c, 0.5, factor, 'tween', { ms: 300 });
  invalidate();
};

app.setHidden = (names) => {
  app.st.hide = [...new Set(names)];
  saveHash(); app.sections.refreshChannels(); invalidate();
};
app.toggleChannel = (name, on) => {
  const hide = new Set(app.st.hide);
  if (on) hide.delete(name); else hide.add(name);
  const chans = app.shown ? app.shown.montage.channels : [];
  if (chans.every((c) => hide.has(c.name))) return app.sections.refreshChannels();   // keep at least one
  app.setHidden([...hide]);
};
let soloSaved = null;
app.solo = (row) => {
  const chans = app.shown ? app.shown.montage.channels : [];
  const ch = chans[row];
  if (!ch) return;
  const visible = chans.filter((c) => !app.st.hide.includes(c.name));
  if (visible.length === 1 && visible[0].name === ch.name) {
    app.setHidden(soloSaved || []);
    soloSaved = null;
  } else {
    soloSaved = app.st.hide.slice();
    app.setHidden(chans.filter((c) => c.name !== ch.name).map((c) => c.name));
  }
};
app.channelsPreset = (mode) => {
  const chans = app.shown ? app.shown.montage.channels : (currentConfig() || { montage: { channels: [] } }).montage.channels;
  if (mode === 'all') app.setHidden([]);
  else if (mode === 'eeg') {
    const hide = chans.filter((c) => !isEegKind(c.kind) || c.kind === 'eog').map((c) => c.name);
    if (hide.length < chans.length) app.setHidden(hide);
  }
};

app.frameItem = (item) => {
  if (!app.rec) return;
  const f = frameItem(item, app.view.target.span, app.view.minSpan, app.rec.duration_s);
  app.view.set(f.t0, f.span, 'tween', { ms: 480 });
  app.cursor = { kind: 'touch', t: (item.t0 + item.t1) / 2, x: null, y: null };
  invalidate();
};
app.stepAnnotation = (dir) => {
  if (!app.rec) return;
  const v = app.view.tween ? app.view.tween.to : app.view.target;
  const tracks = app.ann.tracks.filter((t) => app.ann.laneTracks.includes(t) || app.ann.bandTracks.includes(t));
  const c = app.cursor.kind === 'touch' && app.cursor.t != null ? app.cursor.t : v.t0 + v.span / 2;
  const hit = stepItem(tracks, c, dir, app.ann.isOn);
  if (hit) { app.frameItem(hit.item); app.sections.highlightAnnotation(hit.item); }
};

// ---------------------------------------------------------------------------
// Theme

const THEME_KEY = 'eegview-theme';
function storedTheme() { try { return localStorage.getItem(THEME_KEY) || 'auto'; } catch { return 'auto'; } }
app.theme = storedTheme();
function applyTheme() {
  const root = document.documentElement;
  if (app.theme === 'auto') root.removeAttribute('data-theme'); else root.setAttribute('data-theme', app.theme);
  readPalette();
  if (app.ann.tracks.length) applyAnnotationColors();
  app.sections && app.sections.refreshTheme();
  app.sections && app.sections.refreshAnnotations();
  app.sections && app.sections.refreshDisplay();
  invalidate();
}
app.setTheme = (t) => {
  app.theme = t;
  try { localStorage.setItem(THEME_KEY, t); } catch { /* private mode */ }
  applyTheme();
};
app.cycleTheme = () => {
  const sysDark = matchMedia('(prefers-color-scheme: dark)').matches;
  // auto -> the opposite of the system -> the system's own -> auto
  const order = sysDark ? ['auto', 'light', 'dark'] : ['auto', 'dark', 'light'];
  app.theme = order[(order.indexOf(app.theme) + 1) % 3];
  try { localStorage.setItem(THEME_KEY, app.theme); } catch { /* private mode */ }
  applyTheme();
};

function readPalette() {
  const cs = getComputedStyle(document.documentElement);
  const g = (n) => cs.getPropertyValue(n).trim();
  const pal = {
    dark: g('--is-dark') === '1',
    bg: g('--c-plot'), chrome: g('--c-chrome'), line: g('--c-line'),
    ink: g('--c-ink'), muted: g('--c-muted'), faint: g('--c-faint'),
    accent: g('--c-accent'), accentSoft: g('--c-accent-soft'), onAccent: g('--c-on-accent'), error: g('--c-error'),
    left: g('--c-left'), right: g('--c-right'), mid: g('--c-mid'), other: g('--c-other'),
    grid: g('--c-grid'), gridStrong: g('--c-grid-strong'), onBar: g('--c-on-bar'),
    annot: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => g(`--a${i}`)),
    stage: { W: g('--s-w'), R: g('--s-r'), N1: g('--s-n1'), N2: g('--s-n2'), N3: g('--s-n3'), other: g('--c-faint') },
  };
  app.pal = pal;
  // The change ramp: transparent to the accent.
  app.rampCss = (f) => rgba(pal.accent, 0.9 * clamp(f, 0, 1));
  app.ramp = (f) => rgba(pal.accent, 0.06 + 0.84 * clamp(f, 0, 1));
  P.setFonts(g('--font-ui'), g('--font-mono'));
}

/** Wait for both faces (or 600 ms), then measure and draw; redraw whenever more fonts finish loading. */
function waitForFonts() {
  const done = () => {
    if (app.fontsReady) return;
    app.fontsReady = true;
    readPalette();
    invalidate();
  };
  setTimeout(done, 600);
  if (!document.fonts || !document.fonts.load) { done(); return; }
  Promise.allSettled([
    document.fonts.load('400 12px "Katagami Sans"'), document.fonts.load('600 12px "Katagami Sans"'),
    document.fonts.load('400 12px "Katagami Mono"'),
  ]).then(done);
  document.fonts.addEventListener('loadingdone', () => { readPalette(); invalidate(); });
}

// ---------------------------------------------------------------------------
// Layout mode (desktop / phone) and boot

function applyCompact() {
  app.compact = matchMedia(COMPACT_MQ).matches;
  app.ui.app.classList.toggle('compact', app.compact);
  app.sections.place(app.compact);
  invalidate();
}

async function boot() {
  hideError();
  await Promise.all([loadDatasets(), loadModels()]);
  if (!app.datasets.length) return;
  const st = app.st;
  const wanted = app.datasets.find((d) => d.id === st.ds && d.status !== 'offline');
  const ds = wanted || app.datasets.find((d) => d.id === 'synthetic') || app.datasets.find((d) => d.status !== 'offline');
  if (!ds) return;
  if (wanted && st.rec) {
    await app.openDataset(ds.id);
    app.openRecording({ id: st.rec, name: st.rec.split('/').pop().replace(/\.[a-z0-9]+$/i, '') }, { restore: true });
  } else {
    await app.openDataset(ds.id, { openFirst: true });
  }
}

function init() {
  app.ui = buildShell(document.getElementById('app'));
  // Panels take their stored open/closed state without animating on load.
  app.ui.app.classList.add('booting');
  requestAnimationFrame(() => requestAnimationFrame(() => app.ui.app.classList.remove('booting')));
  readPalette();
  app.sections = buildSections(app);
  applyTheme();
  applyCompact();
  matchMedia(COMPACT_MQ).addEventListener('change', applyCompact);
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (app.theme === 'auto') applyTheme(); });
  new ResizeObserver(() => invalidate()).observe(app.ui.plotWrap);
  window.addEventListener('resize', invalidate);
  bindCanvas(app);
  waitForFonts();
  app.ui.bannerClose.onclick = hideError;
  // A hash typed or pasted by the user (replaceState does not fire this).
  window.addEventListener('hashchange', () => {
    const st = decodeState(location.hash);
    const sameRec = st.ds === app.st.ds && st.rec === app.st.rec && app.rec;
    // A hash without a sensitivity keeps the one chosen for this recording when it opened.
    if (sameRec && !st.sensSet) st.sens = app.st.sens;
    app.st = st;
    if (app.pred) app.pred.fromHash(st);
    if (!sameRec) { app.wanted = { t: st.t, s: st.s }; app.rec = null; boot(); return; }
    if (st.m && app.rec.montages.some((m) => m.id === st.m && m.available)) app.montageId = st.m;
    if (st.t != null && st.s != null) app.view.set(st.t, st.s, 'tween', { ms: 420 });
    app.model = app.models.find((m) => m.id === st.model) || app.model;
    applyTrackVisibility();
    app.sections.refreshDisplay(); app.sections.refreshChannels(); app.sections.refreshAnnotations(); app.sections.refreshModel();
    app.sections.refreshTrends && app.sections.refreshTrends();
    invalidate();
  });
  boot();
  invalidate();
}

init();
