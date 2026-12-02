import test from 'node:test';
import assert from 'node:assert/strict';
import { electrode, channelElectrodes, TEN_TWENTY, Interpolator, buildMap, isolines, viridis, twoDigits } from '../../eegview/web/js/headmap.js';
import {
  MODES, modeValue, formatModeValue, fmtRatio, fmtSigned, fmtHz, fmtPct, scopeLine, asymBar, sideRows, facts, wantedScope,
} from '../../eegview/web/js/measures.js';

const close = (a, b, eps = 1e-3) => Math.abs(a - b) < eps;
const pos = (n) => { const e = electrode(n); return [e.x, e.y]; };

test('placement: landmarks, left on the left, nose up', () => {
  assert.ok(close(pos('Cz')[0], 0) && close(pos('Cz')[1], 0));
  assert.ok(close(pos('Fpz')[1], 0.8));
  assert.ok(close(pos('T7')[0], -0.8) && close(pos('T7')[1], 0));
  assert.ok(close(pos('C3')[0], -0.4));
  assert.ok(close(pos('Oz')[1], -0.8));
  const [x, y] = pos('F3');
  assert.ok(x < -0.3 && x > -0.6 && y > 0.3 && y < 0.6, `F3 at ${x},${y}`);
  assert.equal(electrode('F3').side, 'L');
  assert.equal(electrode('F4').side, 'R');
  assert.equal(electrode('FZ').side, 'Z');
});

test('placement: left/right mirror for every 10-20 pair', () => {
  for (const [l, r] of [['Fp1', 'Fp2'], ['F7', 'F8'], ['F3', 'F4'], ['T3', 'T4'], ['C3', 'C4'], ['T5', 'T6'], ['P3', 'P4'], ['O1', 'O2'], ['FC5', 'FC6'], ['TP9', 'TP10']]) {
    const a = pos(l), b = pos(r);
    assert.ok(close(a[0], -b[0]) && close(a[1], b[1]), `${l}/${r}`);
  }
});

test('placement: old and new temporal names share a position and keep the file\'s name', () => {
  for (const [old, neu] of [['T3', 'T7'], ['T4', 'T8'], ['T5', 'P7'], ['T6', 'P8']]) {
    assert.deepEqual(pos(old), pos(neu));
    assert.equal(electrode(old).key, electrode(neu).key);
    assert.equal(electrode(old).name, old);
    assert.equal(electrode(neu.toLowerCase()).name, neu);
  }
  assert.equal(electrode('FP1').name, 'Fp1');
  assert.equal(electrode('EEG Fz-REF').name, 'Fz');
  assert.equal(electrode('AFZ').name, 'AFz');
  assert.ok(electrode('CP5'), '10-10 sites outside the 10-20 set are placed');
  assert.equal(electrode('ECG'), null);
  assert.equal(electrode('XYZ9'), null);
});

test('channel electrodes: bipolar pairs, references dropped, unknown names ignored', () => {
  assert.deepEqual(channelElectrodes('FP1-F7').map((e) => e.name), ['Fp1', 'F7']);
  assert.deepEqual(channelElectrodes('EEG C3-REF').map((e) => e.name), ['C3']);
  assert.deepEqual(channelElectrodes('C3-M2').map((e) => e.name), ['C3']);
  assert.deepEqual(channelElectrodes('T7-P7').map((e) => e.name), ['T7', 'P7']);
  assert.deepEqual(channelElectrodes('ECG'), []);
});

const ten20 = () => TEN_TWENTY.map((n) => pos(n));

test('spline: reproduces the electrode values at the electrodes', () => {
  const pts = ten20();
  const it = Interpolator.create(pts);
  const values = pts.map(([x, y]) => Math.sin(3 * x) + 2 * y * y);
  pts.forEach(([x, y], i) => assert.ok(close(it.valueAt(values, x, y), values[i]), `at ${x},${y}`));
});

test('spline: constant values give a flat map; smooth and bounded in between', () => {
  const it = Interpolator.create(ten20());
  const flat = it.grid(new Array(19).fill(7.5), 32, 1);
  const inside = [...flat].filter(Number.isFinite);
  assert.ok(inside.length > 600);
  assert.ok(inside.every((v) => close(v, 7.5, 1e-4)));
  assert.ok(Number.isNaN(flat[0]), 'the corner is outside the head');
  // A left-right ramp: neighbouring cells differ by little, and values stay near the electrode range.
  const vals = ten20().map(([x]) => x);
  const res = 48, gr = it.grid(vals, res, 1);
  let maxStep = 0;
  for (let r = 0; r < res; r++) for (let c = 0; c < res - 1; c++) {
    const a = gr[r * res + c], b = gr[r * res + c + 1];
    if (Number.isFinite(a) && Number.isFinite(b)) maxStep = Math.max(maxStep, Math.abs(a - b));
  }
  assert.ok(maxStep < 0.1, `largest step ${maxStep}`);
  assert.ok([...gr].filter(Number.isFinite).every((v) => v > -1.2 && v < 1.2));
});

test('buildMap: a missing electrode is left out; ratios use a log scale; fewer than four gives null', () => {
  const els = TEN_TWENTY.map((n, i) => ({ ...electrode(n), value: 1 + i }));
  els[3].value = null;
  const m = buildMap(els);
  assert.equal(m.used.size, 18);
  assert.ok(!m.used.has(els[3].key));
  assert.equal(m.lo, 1); assert.equal(m.hi, 19);
  const r = buildMap(els.map((e, i) => ({ ...e, value: i === 0 ? 0.5 : i === 1 ? 2 : e.value == null ? null : 1 })), { log: true });
  assert.ok(close(r.lo, 0.5) && close(r.hi, 2));
  assert.ok(close(r.logLo, Math.log(0.5)));
  assert.equal(buildMap(els.slice(0, 3)), null);
  // With the missing electrode, the map still passes through the others.
  const it = Interpolator.create(els.filter((e) => e.value != null).map((e) => [e.x, e.y]));
  const vs = els.filter((e) => e.value != null);
  assert.ok(close(it.valueAt(vs.map((e) => e.value), vs[5].x, vs[5].y), vs[5].value));
});

test('isolines of a ramp follow the level; viridis ends', () => {
  const res = 16;
  const grid = Float32Array.from({ length: res * res }, (_, k) => -1 + ((k % res) + 0.5) * 2 / res);
  const segs = isolines(grid, res, 0.3);
  assert.equal(segs.length, res - 1);
  assert.ok(segs.flat().every((p) => close(p[0], 0.3, 1e-5)));
  assert.deepEqual(viridis(0), [0x44, 0x01, 0x54]);
  assert.deepEqual(viridis(1), [0xfd, 0xe7, 0x25]);
});

test('formatting', () => {
  assert.equal(twoDigits(0.04213), '0.042');
  assert.equal(twoDigits(4.213), '4.2');
  assert.equal(twoDigits(42.13), '42');
  assert.equal(twoDigits(null), '–');
  assert.equal(fmtRatio(1.2345), '1.23');
  assert.equal(fmtRatio(0.0312), '0.031');
  assert.equal(fmtRatio(0.0187), '0.019');
  assert.equal(fmtRatio(0.004), '0.0040');
  assert.equal(fmtRatio(0.37), '0.37');
  assert.equal(fmtRatio(0), '0.00');
  assert.equal(fmtRatio(null), '–');
  assert.equal(fmtSigned(0.123), '+0.12');
  assert.equal(fmtSigned(-0.123), '−0.12');
  assert.equal(fmtSigned(-0.001), '0.00');
  assert.equal(fmtSigned(undefined), '–');
  assert.equal(fmtHz(10), '10.0 Hz');
  assert.equal(fmtPct(0.976), '98 %');
  const alpha = MODES.find((m) => m.id === 'alpha'), adr = MODES.find((m) => m.id === 'adr');
  const el = { rel: [0.4, 0.2, 0.3, 0.1, 0], adr: 0.75 };
  assert.equal(modeValue(alpha, el), 30);
  assert.equal(modeValue(adr, el), 0.75);
  assert.equal(modeValue(alpha, { rel: null }), null);
  assert.equal(formatModeValue(alpha, 30), '30%');
  assert.equal(formatModeValue(adr, 0.75), '0.75');
});

test('scope line: page or selection, window count, sampled', () => {
  assert.equal(scopeLine({ t0: 80, t1: 90, segments: 9 }), 'Page 00:01:20 – 00:01:30 · 9 windows');
  assert.equal(scopeLine({ kind: 'selection', t0: 80, t1: 82, segments: 1 }), 'Selection 00:01:20 – 00:01:22 · 1 window');
  assert.equal(scopeLine({ t0: 0, t1: 3600, segments: 120, sampled: true }), 'Page 00:00:00 – 01:00:00 · 120 windows · sampled');
  assert.equal(scopeLine({ t0: 1.5, t1: 3.5, segments: 1 }), 'Page 00:00:01.5 – 00:00:03.5 · 1 window');
  // A selection under 1 s falls back to the page; no selection yet is fine.
  assert.equal(wantedScope({ t0: 10, span: 10 }, { t0: 12, t1: 12.5 }).kind, 'page');
  assert.equal(wantedScope({ t0: 10, span: 10 }, undefined).t1, 20);
  assert.deepEqual(wantedScope({ t0: 10, span: 10 }, { t0: 15, t1: 12, row: 0 }), { kind: 'selection', t0: 12, t1: 15 });
});

test('asymmetry bar extends toward the slower side (the lower alpha/delta)', () => {
  // Left ADR 0.5, right 1.5: AI = −0.5, the left is slower: the bar goes left.
  assert.deepEqual(asymBar((0.5 - 1.5) / (0.5 + 1.5)), { side: 'L', frac: 1 });
  assert.deepEqual(asymBar(0.1), { side: 'R', frac: 0.2 });
  assert.deepEqual(asymBar(0), { side: '', frac: 0 });
  assert.deepEqual(asymBar(null), { side: '', frac: 0 });
});

const reply = {
  available: true, global_electrodes: 16,
  territories: [
    { id: 'ACA_L', label: 'ACA', side: 'L', electrodes: ['FP1', 'F3'], adr: 1 },
    { id: 'ACA_R', label: 'ACA', side: 'R', electrodes: ['FP2', 'F4'], adr: 2 },
    { id: 'ACA_mid', label: 'ACA', side: 'M', electrodes: ['FZ', 'CZ'], adr: null },
    { id: 'MCA_L', label: 'MCA', side: 'L', electrodes: ['F7', 'T3', 'C3', 'P3'], adr: null },
    { id: 'MCA_R', label: 'MCA', side: 'R', electrodes: ['F8', 'T4', 'C4', 'P4'], adr: 1 },
  ],
  regions: [
    { id: 'frontal_L', label: 'Frontal', side: 'L', electrodes: ['FP1', 'F3', 'F7'], adr: 3 },
    { id: 'frontal_R', label: 'Frontal', side: 'R', electrodes: ['FP2', 'F4', 'F8'], adr: 1 },
    { id: 'midline', label: 'Midline', side: 'M', electrodes: ['FZ'], adr: 1 },
  ],
  hemispheres: { L: { adr: 1 }, R: { adr: 1 } },
  asymmetry: { territories: [{ id: 'ACA', ai_adr: -0.3333 }, { id: 'MCA', ai_adr: null }], hemisphere_ai_adr: 0, pdbsi: { all: 0.12 } },
  global: { adr: 1.5, theta_beta: 2, slow_fast: 0.5 },
  peak: { posterior_hz: null }, sef95: { left: 18, right: null },
  electrodes: [{ clean: 1 }, { clean: 0.5 }],
};

test('sides table rows: territories, regions, hemisphere; electrodes in the title', () => {
  const t = sideRows(reply, 'territories');
  assert.deepEqual(t.map((r) => r.label), ['ACA', 'MCA', 'Hemisphere']);
  assert.equal(t[0].ai, -0.3333);
  assert.equal(t[1].l, null);
  assert.equal(t[1].ai, null);
  assert.match(t[0].title, /Left: Fp1 F3/);
  const g = sideRows(reply, 'regions');
  assert.deepEqual(g.map((r) => r.label), ['Frontal', 'Hemisphere']);
  assert.ok(close(g[0].ai, 0.5));
  assert.deepEqual(sideRows({ available: false }), []);
});

test('facts: values, missing values, the whole-head electrode count', () => {
  const f = Object.fromEntries(facts(reply).map(([k, v]) => [k, v]));
  assert.equal(f['Alpha/delta, whole head (16 electrodes)'], '1.50');
  assert.equal(f['Posterior rhythm'], 'no clear peak');
  assert.equal(f['Spectral edge 95 %'], '18.0 / – Hz');
  assert.equal(f['Clean signal'], '75 %');
  assert.equal(f['Symmetry index'], '0.12');
  assert.ok(facts({ ...reply, global_electrodes: 19 }).some(([k]) => k === 'Alpha/delta, whole head'));
});
