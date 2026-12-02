import test from 'node:test';
import assert from 'node:assert/strict';
import { normChannel, electrodesOf, channelSide, channelMatches, matchingRows, modelRowMatches, shortName } from '../../eegview/web/js/channels.js';
import { computeLayout, xOf, tOf, hitRegion, snapper, rowStack, GROUP_GAP, clampPanelWidth, PANEL_LIMITS, MIN_PLOT_W, navX, navT } from '../../eegview/web/js/layout.js';
import { View } from '../../eegview/web/js/view.js';
import {
  assignColors, prepareTrack, itemsInRange, itemsAt, stepItem, frameItem, voteShares, voteColor, normStage, colorKey,
  sortItems, flattenItems,
} from '../../eegview/web/js/annotations.js';
import { gridWindows, offsetFor, tokenAt, ModelRunner, runScale, scaled } from '../../eegview/web/js/model.js';
import { encodeState, decodeState, DEFAULTS } from '../../eegview/web/js/state.js';

// ------------------------------------------------------------------ channels

test('channel names normalise (prefix, reference, old/new 10-20 names)', () => {
  assert.equal(normChannel('EEG Fp1-REF'), 'FP1');
  assert.equal(normChannel('EEG T7-LE'), 'T3');
  assert.equal(normChannel('P8-O2'), 'T6-O2');
  assert.deepEqual(electrodesOf('FP1-F7'), ['FP1', 'F7']);
  assert.deepEqual(electrodesOf('EEG C3-REF'), ['C3']);
  assert.equal(shortName('EEG Fp1-REF'), 'Fp1');
  assert.equal(shortName('FP1-F7'), 'FP1-F7');
  assert.equal(shortName('ECG'), 'ECG');
  assert.equal(shortName('EOG horizontal'), 'EOG');
  assert.equal(shortName('Resp oro-nasal'), 'Resp');
  assert.equal(shortName('EEG Fpz-Cz'), 'Fpz-Cz');
  assert.equal(shortName('EOG E1-M2'), 'E1-M2');
});

test('side of the head: odd left, even right, z midline', () => {
  assert.equal(channelSide('FP1-F7'), 'L');
  assert.equal(channelSide('EEG Fp2-REF'), 'R');
  assert.equal(channelSide('FZ-CZ'), 'Z');
  assert.equal(channelSide('C3-CZ'), 'L');
  assert.equal(channelSide('FP1-FP2'), '');
  assert.equal(channelSide('ECG'), '');
});

test('annotation channel matching: electrode in the row, derivation equal', () => {
  assert.ok(channelMatches('FP1-F7', 'F7'));
  assert.ok(channelMatches('EEG F7-REF', 'f7'));
  assert.ok(channelMatches('F7-T3', 'T7'), 'T7 = T3');
  assert.ok(!channelMatches('FP1-F3', 'F7'));
  assert.ok(channelMatches('FP1-F7', 'Fp1-F7'));
  assert.ok(!channelMatches('F7-FP1', 'FP1-F7'), 'a derivation must be equal');
  assert.deepEqual(matchingRows(['FP1-F7', 'F7-T3', 'T3-T5', 'FP2-F8'], 'F7'), [0, 1]);
  // TUH TCP derivations that end in an ear electrode stay derivations (not "any row with T4")
  const tcp = ['F8-T4', 'T4-T6', 'A1-T3', 'C4-T4', 'T4-A2', 'FP1-F7'];
  assert.deepEqual(matchingRows(tcp, 'T4-A2'), [4]);
  assert.deepEqual(matchingRows(tcp, 'A1-T3'), [2]);
  assert.ok(channelMatches('EEG F7-REF', 'F7'), 'a -REF suffix still names one electrode');
  // a derivation no row shows falls back to the rows of its two electrodes alone
  const ref = ['EEG FP1-REF', 'EEG F7-REF', 'EEG T3-REF', 'EEG A2-REF', 'EEG T4-REF'];
  assert.deepEqual(matchingRows(ref, 'FP1-F7'), [0, 1]);
  assert.deepEqual(matchingRows(ref, 'T4-A2'), [3, 4]);
  assert.deepEqual(matchingRows(['FP1', 'F7', 'FZ'], 'FP1-F7'), [0, 1], 'average-reference rows');
  assert.deepEqual(matchingRows(['FP1-F3', 'F7-T3', 'T3-C3'], 'A1-T3'), [], 'no bipolar row that only shares T3');
  assert.ok(modelRowMatches('EEG Fp1-REF', 'FP1'));
  assert.ok(!modelRowMatches('FP1-F7', 'FP1'));
});

// ------------------------------------------------------------------ layout

test('layout: device-pixel edges, contiguous rows, shared geometry', () => {
  for (const dpr of [1, 2, 3]) {
    const L = computeLayout({ width: 1001, height: 703, dpr, nRows: 19, lanes: [{ id: 'a', h: 18 }, { id: 'b', h: 42 }] });
    const onGrid = (v) => Math.abs(v * dpr - Math.round(v * dpr)) < 1e-9;
    for (const v of [L.plot.x0, L.plot.x1, L.traces.y0, L.traces.y1, L.nav.y0, L.nav.y1]) assert.ok(onGrid(v));
    assert.ok(L.rows[0].y0 >= L.traces.y0 && L.rows[0].y0 - L.traces.y0 <= 5, 'first row near the top');
    assert.ok(L.rows.at(-1).y1 <= L.traces.y1 && L.traces.y1 - L.rows.at(-1).y1 <= 5, 'last row near the foot');
    for (let i = 1; i < L.rows.length; i++) assert.equal(L.rows[i].y0, L.rows[i - 1].y1, 'no gaps between rows');
    for (const r of L.rows) assert.ok(onGrid(r.y0) && onGrid(r.y1));
    assert.equal(L.lanes[0].y1, L.lanes[1].y0);
    assert.ok(L.lanes[0].y0 >= L.ruler.y1 && L.lanes[1].y1 <= L.traces.y0);
    assert.ok(L.traces.y1 < L.nav.y0);
    assert.equal(L.traces.y1, L.foot.y0, 'the plot ends where the foot (navigator strip) starts');
    assert.ok(onGrid(L.nav.x0) && onGrid(L.nav.x1));
  }
});

test('layout: chain gaps of 0.6 row between montage groups', () => {
  const st = rowStack([1, 1, 1, 1, 1], [0, 0, 1, 1, -1]);
  assert.deepEqual(st.before, [0, 0, GROUP_GAP, 0, GROUP_GAP]);
  assert.ok(Math.abs(st.total - (5 + 2 * GROUP_GAP)) < 1e-9);
  // A hidden row does not start a chain; the next visible row of another group does.
  const hid = rowStack([1, 0, 1], [0, 1, 2]);
  assert.deepEqual(hid.before, [0, 0, GROUP_GAP]);
  // No groups, no gaps.
  assert.deepEqual(rowStack([1, 1], undefined).before, [0, 0]);
  const L = computeLayout({ width: 800, height: 600, dpr: 1, rowWeights: [1, 1, 1], rowGroups: [0, 0, 1] });
  const gap = L.rows[2].y0 - L.rows[1].y1;
  assert.ok(Math.abs(gap - GROUP_GAP * L.rowH) <= 1, `gap ${gap} vs ${GROUP_GAP * L.rowH}`);
  assert.equal(L.rows[1].y0, L.rows[0].y1);
});

test('layout: the navigator spans the full width with side margins', () => {
  const L = computeLayout({ width: 1200, height: 700, dpr: 2, nRows: 4 });
  assert.equal(L.nav.x0, 16);
  assert.equal(L.nav.x1, 1184);
  assert.equal(L.nav.y1 - L.nav.y0, 40);
  assert.equal(navX(L, 600, 0), 16);
  assert.ok(Math.abs(navT(L, 600, navX(L, 600, 123)) - 123) < 1e-9);
  const P = computeLayout({ width: 375, height: 700, dpr: 3, compact: true, nRows: 4 });
  assert.ok(P.nav.x1 <= 375 && P.gutter.x1 <= 46);
});

test('panel widths: clamped to limits and leave the plot at least 320 px', () => {
  assert.equal(clampPanelWidth('left', 100, 1600), PANEL_LIMITS.left.min);
  assert.equal(clampPanelWidth('left', 900, 1600), PANEL_LIMITS.left.max);
  assert.equal(clampPanelWidth('right', 900, 1600), PANEL_LIMITS.right.max);
  assert.equal(clampPanelWidth('right', 300.4, 1600), 300);
  // 1200 wide, the other panel takes 300: the right panel may take at most 1200 - 300 - 320 = 580 -> its own max.
  assert.equal(clampPanelWidth('right', 600, 1200, 300), PANEL_LIMITS.right.max);
  // 1000 wide, other panel 400: room 1000 - 400 - 320 = 280.
  assert.equal(clampPanelWidth('right', 600, 1000, 400), 280);
  // 1000 wide, other panel 500: room 180 is below the minimum, so the minimum wins.
  assert.equal(clampPanelWidth('right', 600, 1000, 500), PANEL_LIMITS.right.min);
  assert.equal(clampPanelWidth('left', 470, 700, 0), 700 - MIN_PLOT_W);
  assert.equal(clampPanelWidth('left', NaN, 1600), PANEL_LIMITS.left.def);
});

test('layout: row weights free the space of hidden rows', () => {
  const L = computeLayout({ width: 800, height: 600, dpr: 2, rowWeights: [1, 0, 1, 0.5] });
  assert.equal(L.rows[1].h, 0);
  assert.ok(Math.abs(L.rows[0].h - L.rows[2].h) <= 0.5);
  assert.ok(Math.abs(L.rows[3].h - L.rows[0].h / 2) <= 0.5);
  assert.ok(L.rows.at(-1).y1 <= L.traces.y1);
});

test('layout: x <-> t round trip and hit regions', () => {
  const L = computeLayout({ width: 1000, height: 600, dpr: 1, nRows: 4, lanes: [{ id: 'ann:x', h: 18 }] });
  const v = { t0: 30, span: 10 };
  assert.equal(xOf(L, v, 30), L.plot.x0);
  assert.equal(xOf(L, v, 40), L.plot.x1);
  assert.ok(Math.abs(tOf(L, v, xOf(L, v, 33.3)) - 33.3) < 1e-9);
  assert.equal(hitRegion(L, 10, L.rows[1].yc).region, 'gutter');
  assert.equal(hitRegion(L, 10, L.rows[1].yc).row, 1);
  assert.equal(hitRegion(L, 500, L.rows[2].yc).region, 'plot');
  assert.equal(hitRegion(L, 500, (L.lanes[0].y0 + L.lanes[0].y1) / 2).region, 'lane');
  assert.equal(hitRegion(L, 500, (L.nav.y0 + L.nav.y1) / 2).region, 'nav');
  assert.equal(hitRegion(L, 500, 5).region, 'ruler');
  const s = snapper(2);
  assert.equal(s.line(10.2), 10.25);
});

const isCompact = (w) => w <= 700;
test('layout: phone gutter is narrow', () => {
  const L = computeLayout({ width: 375, height: 600, dpr: 3, compact: isCompact(375), nRows: 4 });
  assert.ok(L.gutter.x1 <= 48 && L.plot.x1 <= 375);
});

// ------------------------------------------------------------------ view

test('view: easing converges exactly and keeps the zoom anchor', () => {
  const v = new View();
  v.setDuration(600);
  v.set(100, 20, 'none');
  const fx = 0.25, tA = 100 + fx * 20;
  v.zoomAbout(tA, fx, 0.5, 'ease');
  let now = 0;
  for (let i = 0; i < 200 && v.moving; i++) {
    v.step(now += 16);
    assert.ok(Math.abs(v.disp.t0 + fx * v.disp.span - tA) < 1e-9, 'anchor holds while easing');
  }
  assert.ok(!v.moving);
  assert.deepEqual(v.disp, { t0: tA - fx * 10, span: 10 });
});

test('view: tween is clock driven and lands exactly', () => {
  const v = new View();
  v.setDuration(600);
  v.set(0, 10, 'none');
  v.step(1000);
  v.set(8, 10, 'tween', { ms: 300 });
  v.step(1000);           // start
  v.step(1150);
  assert.ok(v.disp.t0 > 0 && v.disp.t0 < 8);
  v.step(2000);           // late frame (throttled rAF): finishes, no overshoot
  assert.deepEqual(v.disp, { t0: 8, span: 10 });
  assert.equal(v.tween, null);
});

test('view: clamps to the recording and minimum span', () => {
  const v = new View();
  v.setDuration(100);
  v.set(-5, 0.01, 'none');
  assert.deepEqual(v.disp, { t0: 0, span: 0.5 });
  v.set(99, 10, 'none');
  assert.deepEqual(v.disp, { t0: 90, span: 10 });
  v.set(0, 1000, 'none');
  assert.deepEqual(v.disp, { t0: 0, span: 100 });
});

test('view: inertia decays and stops at the end', () => {
  const v = new View();
  v.setDuration(100);
  v.set(10, 10, 'none');
  v.step(0);
  v.fling(0.01);          // 10 s per second
  let now = 0;
  let prev = v.disp.t0;
  for (let i = 0; i < 400 && v.vel !== 0; i++) { v.step(now += 16); assert.ok(v.disp.t0 >= prev); prev = v.disp.t0; }
  assert.equal(v.vel, 0);
  assert.ok(v.disp.t0 > 12 && v.disp.t0 < 20);
  v.set(85, 10, 'none');
  v.fling(1);              // very fast (capped): hits the end and stops there
  for (let i = 0; i < 50 && v.vel !== 0; i++) v.step(now += 16);
  assert.equal(v.disp.t0, 90);
  assert.equal(v.vel, 0);
});

// ------------------------------------------------------------------ annotations

const PAL = ['#111111', '#222222', '#333333'];
const STAGE = { W: '#aaaaaa', R: '#bbbbbb', N1: '#cccccc', N2: '#dddddd', N3: '#eeeeee', other: '#999999' };
function tracks() {
  return [
    prepareTrack({ id: 'sz', kind: 'intervals', labels: ['seizure'], items: [{ t0: 300, t1: 345, label: 'seizure' }] }),
    prepareTrack({ id: 'ev', kind: 'events', labels: ['spike', 'seizure'], items: [
      { t0: 10, t1: 10.2, label: 'spike', channel: 'F7' }, { t0: 20, t1: 20, label: 'spike' }, { t0: 400, t1: 400.5, label: 'seizure' }] }),
    prepareTrack({ id: 'st', kind: 'stages', labels: ['W', 'N1', 'N2', 'N3', 'R'], items: [
      { t0: 0, t1: 30, label: 'W' }, { t0: 30, t1: 60, label: 'N2' }] }),
    prepareTrack({ id: 'v', kind: 'votes', labels: ['seizure', 'spike', 'other'], items: [{ t0: 50, t1: 60, label: 'other', votes: [1, 0, 3] }] }),
  ];
}

test('annotation colours: first appearance, stable across tracks, fixed stages', () => {
  const c = assignColors(tracks(), PAL, STAGE);
  assert.equal(c.get('seizure'), PAL[0]);
  assert.equal(c.get('spike'), PAL[1]);
  assert.equal(c.get('other'), PAL[2]);
  const st = tracks()[2];
  assert.equal(c.get(colorKey(st, 'W')), STAGE.W);
  assert.equal(c.get(colorKey(st, 'N2')), STAGE.N2);
  assert.equal(normStage('Sleep stage 4'), 'N3');
  assert.equal(normStage('REM'), 'R');
});

test('range queries include long items that start before the view', () => {
  const [sz, ev] = tracks();
  assert.equal(itemsInRange(sz, 320, 330).length, 1);
  assert.equal(itemsInRange(sz, 346, 400).length, 0);
  assert.equal(itemsInRange(ev, 19, 21).length, 1);
  assert.equal(itemsAt(ev, 20.05, 0.1).length, 1, 'instant within tolerance');
  assert.equal(itemsAt(sz, 345, 0).length, 0, 'end is exclusive');
});

test('next/previous item and framing', () => {
  const tr = tracks();
  assert.equal(stepItem(tr, 15, 1).item.t0, 20);
  assert.equal(stepItem(tr, 15, -1).item.t0, 10);
  assert.equal(stepItem(tr, 15, 1, (t, l) => l !== 'spike').item.t0, 30);
  assert.equal(stepItem(tr, 500, 1), null);
  const f = frameItem({ t0: 300, t1: 345 }, 10, 0.5, 600);
  assert.ok(f.span >= 45 / 0.6 - 1e-9 && Math.abs(f.t0 + f.span / 2 - 322.5) < 1e-9);
  const g = frameItem({ t0: 1, t1: 1 }, 10, 0.5, 600);
  assert.deepEqual(g, { t0: 0, span: 10 }, 'clamped at the start');
});

test('votes: shares and mixed colour', () => {
  const v = tracks()[3];
  const c = assignColors(tracks(), ['#ff0000', '#00ff00', '#0000ff'], STAGE);
  const s = voteShares(v, v.items[0]);
  assert.deepEqual(s.map((x) => [x.label, x.count]), [['seizure', 1], ['other', 3]]);
  assert.ok(Math.abs(s[1].share - 0.75) < 1e-9);
  const mixed = voteColor(v, v.items[0], c);
  assert.match(mixed, /^#[0-9a-f]{6}$/);
});

test('annotation list sorting', () => {
  const rows = flattenItems(tracks());
  assert.equal(sortItems(rows, 'time')[0].t0, 0);
  assert.equal(sortItems(rows, 'time', false)[0].t0, 400);
  assert.equal(sortItems(rows, 'channel', false)[0].channel, 'F7');
});

// ------------------------------------------------------------------ model

test('model grid: windows from the offset, partial last window, token lookup', () => {
  const w = gridWindows(0, 25, 10, 0, 600);
  assert.deepEqual(w.map((x) => x.k), [0, 1, 2]);
  const o = gridWindows(0, 25, 10, 3.2, 600);
  assert.deepEqual(o.map((x) => x.start), [3.2, 13.2, 23.2]);
  const end = gridWindows(590, 600, 10, 3, 600);
  assert.equal(end.at(-1).full, false);
  assert.ok(Math.abs(offsetFor(123.2, 10) - 3.2) < 1e-9);
  const model = { window_s: 10, token_edges_s: [0, 0.32, 0.64, 10] };
  assert.deepEqual(tokenAt(10.5, model, 0, 600), { k: 1, j: 1, local: 0.5 });
  assert.equal(tokenAt(1, model, 3.2, 600), null, 'before the offset grid');
  const sc = runScale({ rows: [{ change: [0, 0.3, 0.5] }, { change: [0, 0.1] }], change_all: { change: [0, 0.04, 0.08] } });
  assert.deepEqual(sc.rows, { lo: 0.1, hi: 0.5 });  // the first token of each row is left out
  assert.deepEqual(sc.all, { lo: 0.04, hi: 0.08 });
  assert.ok(Math.abs(scaled(0.3, sc.rows) - 0.5) < 1e-12);
  assert.equal(scaled(0.9, sc.rows), 1);
  assert.deepEqual(runScale({ rows: [{ change: [0, 0.3] }], change_all: null }).rows, { lo: 0, hi: 0.3 });
});

test('ModelRunner: at most N at a time, cached, queued replaced', async () => {
  let running = 0, peak = 0;
  const done = [];
  const r = new ModelRunner({
    maxConcurrent: 2,
    run: async (p) => { running++; peak = Math.max(peak, running); await new Promise((s) => setTimeout(s, 5)); running--; done.push(p.t0); return { t0: p.t0 }; },
  });
  r.request([0, 10, 20, 30].map((t0) => ({ key: 'k' + t0, params: { t0 } })));
  r.request([20, 40].map((t0) => ({ key: 'k' + t0, params: { t0 } })));    // 30 dropped (not started)
  await new Promise((s) => setTimeout(s, 40));
  assert.equal(peak, 2);
  assert.deepEqual(done.sort((a, b) => a - b), [0, 10, 20, 40]);
  assert.equal(r.get('k30'), null);
  assert.equal(r.get('k40').status, 'ok');
  const before = done.length;
  r.request([{ key: 'k0', params: { t0: 0 } }]);
  await new Promise((s) => setTimeout(s, 10));
  assert.equal(done.length, before, 'cached result is not rerun');
});

// ------------------------------------------------------------------ state

test('hash state round trip, defaults omitted, junk rejected', () => {
  const st = { ...DEFAULTS, ds: 'chb mit', rec: 'chb01/chb01_03.edf', t: 12.345678, s: 30, m: 'banana', hp: 1, lp: 30, n: 60, sens: 100, sensSet: true,
    neg: true, hide: ['EEG Fp1-REF', 'a,b'], lanesOff: ['stages'], onTraces: [], labelsOff: ['events:spike'], model: 'final',
    mw: true, mt: true, mf: false, mo: 3.2, mp: true };
  const h = encodeState(st);
  const back = decodeState('#' + h);
  assert.deepEqual(back, { ...st, t: 12.346 });
  assert.equal(encodeState({ ...DEFAULTS }), '');
  const d = decodeState('#hp=7&lp=abc&sens=69&t=-3&s=0&n=50');
  assert.equal(d.hp, DEFAULTS.hp);
  assert.equal(d.lp, DEFAULTS.lp);
  assert.equal(d.sens, DEFAULTS.sens);
  assert.equal(d.sensSet, false, 'a junk sensitivity is not a choice');
  assert.ok(!encodeState({ ...DEFAULTS, sens: 200 }).includes('sens'), 'an automatic sensitivity stays out of the link');
  assert.equal(d.t, null);
  assert.equal(d.s, null);
  assert.equal(d.n, 50);
  assert.equal(d.onTraces, null, 'absent means page defaults');
  assert.ok(!/[\s#&]/.test(h.replace(/&/g, '')));
});
