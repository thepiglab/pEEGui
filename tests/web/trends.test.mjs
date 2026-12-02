import test from 'node:test';
import assert from 'node:assert/strict';
import {
  chooseEpoch, epochCount, chunkSize, makeChunks, chunkOrder, freqMedians, relDb, percentileRange, viridis,
  trendChoice, encodeTrendChoice, TrendSet, TrendStore, trendReadout, TREND_ROWS,
} from '../../eegview/web/js/trends.js';
import { computeLayout, hitRegion, TREND_GAP, TREND_PAD_TOP } from '../../eegview/web/js/layout.js';
import { formatSelection, peakToPeak } from '../../eegview/web/js/plot.js';
import { encodeState, decodeState, DEFAULTS } from '../../eegview/web/js/state.js';

test('epoch length: the smallest step giving at most 480 epochs', () => {
  assert.equal(chooseEpoch(300), 2);
  assert.equal(chooseEpoch(960), 2);
  assert.equal(chooseEpoch(961), 5);
  assert.equal(chooseEpoch(2400), 5);
  assert.equal(chooseEpoch(4800), 10);
  assert.equal(chooseEpoch(4801), 20);
  assert.equal(chooseEpoch(3600), 10);
  assert.equal(chooseEpoch(8 * 3600), 60);
  assert.equal(chooseEpoch(22 * 3600), 300);
  assert.equal(chooseEpoch(1e7), 600);
  assert.equal(epochCount(3600, 256, 10), 360);
  assert.equal(epochCount(3605, 256, 10), 361);
});

test('chunk size: at most 60 epochs and under the service sample limit', () => {
  assert.equal(chunkSize(23, 10, 256), 60);
  assert.equal(chunkSize(23, 600, 256), Math.floor(4e7 / (23 * 600 * 256)));
  assert.equal(chunkSize(400, 600, 2048), 1);
  assert.equal(chunkSize(0, 60, 256), 60);
  const c = makeChunks(130, 60);
  assert.deepEqual(c.map((x) => [x.e0, x.e1]), [[0, 60], [60, 120], [120, 130]]);
});

test('chunks are fetched outward from the view', () => {
  assert.deepEqual(chunkOrder(5, 2), [2, 3, 1, 4, 0]);
  assert.deepEqual(chunkOrder(5, 0), [0, 1, 2, 3, 4]);
  assert.deepEqual(chunkOrder(5, 4), [4, 3, 2, 1, 0]);
  assert.deepEqual(chunkOrder(4, 9), [3, 2, 1, 0]);
  assert.deepEqual(chunkOrder(0, 0), []);
  const o = chunkOrder(8, 3);
  assert.equal(new Set(o).size, 8);
});

test('spectrogram: per-frequency median and dB relative to it', () => {
  // 3 epochs x 2 frequencies, epoch-major; NaN and non-positive values are left out.
  const spec = Float32Array.from([1, 10, 4, NaN, 2, 40]);
  const med = freqMedians(spec, 3, 2);
  assert.equal(med[0], 2);
  assert.equal(med[1], 25);
  assert.ok(Math.abs(relDb(20, 2) - 10) < 1e-9);
  assert.ok(Math.abs(relDb(1, 10) + 10) < 1e-9);
  assert.ok(Number.isNaN(relDb(0, 1)));
  assert.ok(Number.isNaN(relDb(1, NaN)));
});

test('percentile range: 2nd to 98th, across several series, log ignores non-positive', () => {
  const a = Array.from({ length: 101 }, (_, i) => i);   // 0..100
  assert.deepEqual(percentileRange(a), [2, 98]);
  assert.deepEqual(percentileRange([Float32Array.from([0, 1, NaN]), [2, 3, 4]], 0, 1, { log: true }), [1, 4]);
  assert.equal(percentileRange([NaN, null]), null);
  const flat = percentileRange([5, 5, 5]);
  assert.ok(flat[0] < 5 && flat[1] > 5);
  const v0 = viridis(0), v1 = viridis(1);
  assert.ok(v0[2] > v0[1] && v1[0] > 200 && v1[1] > 200);   // dark purple to yellow
});

test('trend choice in the hash: defaults, rows, hidden strip', () => {
  const d = trendChoice(null);
  assert.equal(d.on, true);
  assert.deepEqual([...d.rows], ['specL', 'specR', 'adr', 'asym']);
  assert.equal(encodeTrendChoice(true, new Set(['adr', 'specL'])), 'la');
  assert.equal(encodeTrendChoice(false, new Set(['supp'])), '-p');
  const c = trendChoice('-lp');
  assert.equal(c.on, false);
  assert.deepEqual([...c.rows], ['specL', 'supp']);
  assert.equal(trendChoice('').on, false);
  assert.equal(trendChoice('BAD!').set, false);
  for (const tr of [null, 'lras', '-e', '']) {
    const st = { ...DEFAULTS, ds: 'x', rec: 'y', tr };
    assert.equal(decodeState(encodeState(st)).tr, tr);
  }
  assert.equal(decodeState('#tr=%3Cx').tr, null);
  assert.equal(encodeState({ ...DEFAULTS }), '');
});

test('layout: traces + strip + navigator add up; the strip spans the navigator exactly', () => {
  const base = { width: 1200, height: 700, dpr: 2, nRows: 4 };
  const off = computeLayout(base);
  assert.equal(off.trends.rows.length, 0);
  assert.equal(off.trends.y0, off.trends.y1);
  const rows = TREND_ROWS.slice(0, 4).map((r) => ({ id: r.id, h: r.h + TREND_GAP, full: r.h + TREND_GAP }));
  const L = computeLayout({ ...base, trendRows: rows });
  const sum = rows.reduce((a, r) => a + r.h, 0) + TREND_PAD_TOP;
  assert.equal(L.trends.x0, L.nav.x0);
  assert.equal(L.trends.x1, L.nav.x1);
  assert.equal(L.trends.w, L.nav.w);
  assert.equal(off.traces.y1 - L.traces.y1, sum);           // the traces give up exactly the strip's height
  assert.equal(L.nav.y0, off.nav.y0);                       // the navigator stays where it was
  assert.equal(L.foot.y0, L.traces.y1);
  assert.equal(L.trends.y1 - L.foot.y0, sum);
  assert.equal(L.trends.rows[0].y0, L.foot.y0 + TREND_PAD_TOP + TREND_GAP);
  for (let i = 0; i < rows.length; i++) assert.equal(L.trends.rows[i].h, TREND_ROWS[i].h);
  for (let i = 1; i < rows.length; i++) assert.equal(L.trends.rows[i].y0 - L.trends.rows[i - 1].y1, TREND_GAP);
  assert.equal(L.nav.y0 - L.trends.y1, off.nav.y0 - off.foot.y0);
  const r1 = L.trends.rows[1];
  const hit = hitRegion(L, 600, (r1.y0 + r1.y1) / 2);
  assert.equal(hit.region, 'trends');
  assert.equal(hit.id, r1.id);
  assert.equal(hitRegion(L, 600, (L.nav.y0 + L.nav.y1) / 2).region, 'nav');
  assert.equal(hitRegion(off, 600, off.foot.y0 + 2).region, null);
});

test('selection readout: ms under 1 s, Hz under 2 s, peak-to-peak', () => {
  assert.equal(formatSelection(0.32), '320 ms · 3.13 Hz');
  assert.equal(formatSelection(0.05), '50 ms · 20.0 Hz');
  assert.equal(formatSelection(1.5), '1.50 s · 0.67 Hz');
  assert.equal(formatSelection(2.5), '2.50 s');
  assert.equal(formatSelection(12.345, { value: 84.6, unit: 'µV', name: 'Fp1-F7' }), '12.35 s · Fp1-F7 84.6 µV p-p');
  assert.equal(formatSelection(0), '');
  // Samples tile: 1 channel, dt 0.1 s; min-max tile: [min, max] pairs.
  const samples = { tile: { channels: 1, bins: 10, dt: 0.1, t0: 0, validBins: 10, minmax: false, data: Float32Array.from([0, 1, 5, -3, 2, 9, 0, 0, 0, 0]) }, t0: 0, t1: 1 };
  assert.equal(peakToPeak([samples], 0, 0.1, 0.4), 8);
  assert.equal(peakToPeak([samples], 1, 0, 1), null);
  const env = { tile: { channels: 1, bins: 2, dt: 1, t0: 1, validBins: 2, minmax: true, data: Float32Array.from([-2, 3, -10, 1]) }, t0: 1, t1: 3 };
  assert.equal(peakToPeak([env], 0, 1.2, 1.8), 5);
  assert.equal(peakToPeak([env], 0, 1.5, 2.5), 13);
});

test('trend store: view chunk first, two in flight, cache per recording, cancel on another', async () => {
  const calls = [];
  const pending = [];
  const reply = (p) => ({
    available: true, n_epochs: 300, e0: p.e0, e1: p.e1, epoch_s: p.epoch,
    adr: { L: new Array(p.e1 - p.e0).fill(0.5), R: new Array(p.e1 - p.e0).fill(null) },
    ai_adr: new Array(p.e1 - p.e0).fill(-0.1), suppression: [], sef95: { L: [], R: [] },
    spec: { freqs: [1, 2], L: new Array(p.e1 - p.e0).fill([1, 2]), R: new Array(p.e1 - p.e0).fill(null) },
  });
  const store = new TrendStore({
    fetch: (p, signal) => new Promise((res, rej) => {
      calls.push(p);
      signal.addEventListener('abort', () => rej(Object.assign(new Error('aborted'), { name: 'AbortError' })));
      pending.push(() => res(reply(p)));
    }),
    now: () => 0,
  });
  store.open('ds', 'a', 3000, 100, 20, 1500);  // 300 epochs of 10 s, 5 chunks; view at epoch 150 -> chunk 2
  await Promise.resolve(); await Promise.resolve();
  assert.equal(calls.length, 2);
  assert.deepEqual(calls.map((c) => c.e0), [120, 180]);
  pending.shift()();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(calls.length, 3);
  assert.equal(calls[2].e0, 60);
  const set = store.cur;
  assert.equal(set.loaded[130], 1);
  assert.ok(Number.isNaN(set.series.adrR[130]));
  assert.deepEqual(trendReadout(set, 130, 'adr').slice(0, 2), ['α/δ L 0.50 R –', 'asym −0.10']);
  // Another recording: the rest is cancelled, the first set stays cached.
  store.open('ds', 'b', 600, 100, 20);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(set.chunks.filter((c) => c.state === 'loading').length, 0);
  assert.equal(store.open('ds', 'a', 3000, 100, 20), set);
  assert.equal(set.chunks[2].state, 'ok');
});

test('trend store: a smaller allowed chunk from the service rechunks; other errors offer Retry', async () => {
  let n = 0;
  const store = new TrendStore({
    fetch: (p) => {
      n++;
      if (p.e1 - p.e0 > 7) return Promise.reject(new Error('at most 7 epochs of 600 s per request'));
      if (n > 3) return Promise.reject(new Error('boom'));
      return Promise.resolve({ available: true, n_epochs: 20, e0: p.e0, e1: p.e1 });
    },
    now: () => 0,
  });
  const set = store.open('ds', 'x', 20 * 600, 100, 0);
  for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 0));
  assert.equal(set.chunkSize, 7);
  assert.ok(set.error);
  assert.ok(set.chunks.some((c) => c.state === 'error'));
  const ok = new TrendSet('k', 10, 3);
  assert.equal(ok.complete, false);
});
