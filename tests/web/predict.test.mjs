import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  ENCODERS, HEADS, RUNTIME, headById, encoderById, parseHead, applyHead, argmax, modelClass, isMarked, channelPlan,
  headAvailability, readList, assemble, passKey, hopFor, windowsFor, centreOut, chunkStarts, nearestFirst, planRun,
  describePlan, fmtDuration, PredictSet, expertTrack, expertClass, expertLabel, agreement, summarise, stepMarked,
  nextMark, predictReadout, encodePredict, decodePredict, bundleUrl, headUrl, cardUrl, runtimeUrl, bundleOf,
  normConcept, PINNED, nmtType, windowRange, MARKS, electrodesPresent,
} from '../../eegview/web/js/predict.js';
import { encodeState, decodeState } from '../../eegview/web/js/state.js';
import { assignColors } from '../../eegview/web/js/annotations.js';
import { parseSamples } from '../../eegview/web/js/api.js';
import { makeTileBytes } from './mock.mjs';

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

// ---------------------------------------------------------------------------- registry

test('registry: no scores, accuracy or results anywhere', () => {
  const src = readFileSync(new URL('../../eegview/web/js/predict-registry.js', import.meta.url), 'utf8');
  const code = src.replace(/\/\/.*$/gm, '');
  assert.ok(!/scores?\b/i.test(code), 'a scores key in the registry');
  assert.ok(!/auroc|accuracy|bacc|n_test|metric/i.test(code));
  for (const o of [...ENCODERS, ...HEADS]) assert.ok(!('scores' in o));
});

test('registry: encoders, files and heads are consistent', () => {
  assert.deepEqual(ENCODERS.map((e) => e.id), ['xl-clin-40k', 'xl', 'xl-clin', '110m']);   // the first is the default
  for (const e of ENCODERS) {
    assert.match(e.commit, /^[0-9a-f]{40}$/);
    for (const p of ['int8', 'f16']) {
      assert.match(e.files[p].sha256, /^[0-9a-f]{64}$/);
      assert.ok(e.files[p].bytes > 50e6);
    }
    for (const t of e.tasks) { assert.ok(headById(t), t); assert.match(e.heads.files[t][1], /^[0-9a-f]{64}$/); }
  }
  assert.equal(encoderById('xl-clin-40k').tasks.length, 9);
  assert.ok(!encoderById('xl-clin-40k').tasks.includes('hms6'));
  assert.equal(encoderById('110m').tasks.length, 13);
  assert.equal(HEADS.length, 13);
  for (const h of HEADS) {
    assert.equal(h.labels.length, h.classes.length);
    assert.equal(h.tokens.length, h.classes.length);
    assert.equal(h.channels.length, h.ids.length);
    assert.equal(h.T, Math.round(h.window_s * 200));
  }
  assert.equal(headById('hmc').window_s, 30);
  assert.equal(headById('adftd').window_s, 5);
  assert.equal(headById('physionet_mi').window_s, 4);
  assert.deepEqual([...RUNTIME.builds].sort(), ['base', 'mt', 'mt-relaxed', 'relaxed', 'simd']);
});

test('URLs: bundles and heads from each encoder\'s own repo at a pinned commit', () => {
  const xl = encoderById('xl-clin'), k40 = encoderById('xl-clin-40k');
  assert.equal(bundleUrl(xl, 'int8'), `https://huggingface.co/mkieffer/eegfm-encoder-v29-xl-salt-clin/resolve/${xl.commit}/w12b_v29_xl_sc_20k_s1_i8.npz`);
  assert.ok(bundleUrl(xl, 'f16').endsWith('_f16.npz'));
  assert.equal(headUrl(xl, 'chbmit'), `https://huggingface.co/mkieffer/eegfm-encoder-v29-xl-salt-clin/resolve/${xl.commit}/heads/chbmit.json`);
  assert.equal(headUrl(k40, 'siena'), `https://huggingface.co/mkieffer/eegfm-encoder-v29-xl-salt-clin-40k/resolve/${k40.commit}/heads/siena.json`);
  assert.equal(cardUrl(xl), 'https://huggingface.co/mkieffer/eegfm-encoder-v29-xl-salt-clin');
  assert.equal(runtimeUrl('http://127.0.0.1:8772/', 'mt-relaxed'), 'http://127.0.0.1:8772/runtime/mt-relaxed/eegfm_wasm.js');
  assert.equal(runtimeUrl('http://h/sub/page', 'simd', 'eegfm_wasm_bg.wasm'), 'http://h/sub/runtime/simd/eegfm_wasm_bg.wasm');
  const b = bundleOf(encoderById('110m'), 'int8');
  assert.deepEqual([b.key, b.bytes, b.dot7], ['110m.int8', 92109684, true]);
});

test('runtime: every build the worker may pick is in the committed build\'s manifest', () => {
  const sums = readFileSync(new URL('../../eegview/web/runtime/SHA256SUMS', import.meta.url), 'utf8');
  const listed = new Set(sums.trim().split('\n').map((l) => l.split('  ')[1]));
  for (const b of RUNTIME.builds) {
    for (const f of ['eegfm_wasm.js', 'eegfm_wasm_bg.wasm']) assert.ok(listed.has(`${b}/${f}`), `${b}/${f}`);
    const url = runtimeUrl('http://h/', b);
    assert.ok(url.startsWith('http://h/runtime/') && !url.includes('huggingface'));
  }
});

// ---------------------------------------------------------------------------- heads

function fakeHead({ link = 'sigmoid', n = 2, nOut = 1, D = 3, present = null } = {}) {
  return {
    task: 'x', kind: link === 'sigmoid' ? 'binary' : 'multiclass', link, n_classes: n, present_classes: present || [...Array(n).keys()],
    mean: Array(D).fill(1), scale: Array(D).fill(2), coef: Array(nOut * D).fill(0).map((_, i) => (i % D === 0 ? 1 : 0) * (1 + Math.floor(i / D))),
    coef_shape: [nOut, D], intercept: Array(nOut).fill(0), apply: 'z = ...', scores: { note: 'must be dropped' },
    window: { C: 2, T: 2000, ch_ids: [1, 2] },
  };
}

test('parseHead drops the scores block and checks shapes', () => {
  const h = parseHead(fakeHead(), { id: 'x' }, 3);
  assert.ok(!('scores' in h));
  assert.ok(!JSON.stringify(h).includes('must be dropped'));
  assert.throws(() => parseHead(fakeHead(), { id: 'x' }, 4), /features/);
  assert.throws(() => parseHead({ ...fakeHead(), coef: [1] }, { id: 'x' }, 3), /shape/);
  assert.throws(() => parseHead({ ...fakeHead(), link: 'probit' }, { id: 'x' }, 3), /link/);
});

test('applyHead: sigmoid onto the present classes', () => {
  const h = parseHead(fakeHead(), null, 3);
  const p = applyHead(h, [3, 0, 0]);    // z0 = (3 - 1) / 2 = 1 -> logit 1
  close(p[1], 1 / (1 + Math.exp(-1)));
  close(p[0] + p[1], 1);
  const g = parseHead(fakeHead({ present: [1, 0] }), null, 3);
  const q = applyHead(g, [3, 0, 0]);
  close(q[0], 1 / (1 + Math.exp(-1)));   // present_classes swaps which class the logit is for
});

test('applyHead: softmax over the present classes, absent classes 0', () => {
  const h = parseHead(fakeHead({ link: 'softmax', n: 4, nOut: 3, present: [0, 1, 3] }), null, 3);
  const p = applyHead(h, [3, 0, 0]);    // z0 = 1, logits [1, 2, 3]
  const e = [1, 2, 3].map(Math.exp), s = e[0] + e[1] + e[2];
  close(p[0], e[0] / s); close(p[1], e[1] / s); close(p[3], e[2] / s);
  assert.equal(p[2], 0);
  assert.equal(argmax(p), 3);
});

test('model class: binary by the mark, the rest by argmax; marked windows', () => {
  const bin = headById('chbmit'), st = headById('hms6'), sl = headById('hmc');
  assert.equal(modelClass(bin, [0.3, 0.7], 0.5), 1);
  assert.equal(modelClass(bin, [0.3, 0.7], 0.9), 0);
  assert.equal(modelClass(st, [0.1, 0.5, 0.1, 0.1, 0.1, 0.1]), 1);
  assert.equal(isMarked(st, [0, 0, 0, 0, 0, 1]), false);   // "other" is the none class
  assert.equal(isMarked(st, [0, 1, 0, 0, 0, 0]), true);
  assert.equal(isMarked(sl, [1, 0, 0, 0, 0]), false);
});

test('threshold stepping cycles 0.5, 0.7, 0.9', () => {
  assert.deepEqual(MARKS, [0.5, 0.7, 0.9]);
  assert.equal(nextMark(0.5), 0.7);
  assert.equal(nextMark(0.7), 0.9);
  assert.equal(nextMark(0.9), 0.5);
  assert.equal(nextMark(0.5, -1), 0.9);
  assert.equal(nextMark(0.42), 0.5);   // an unknown mark starts again at 0.5
});

// ---------------------------------------------------------------------------- channels

const ref19 = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4', 'T4', 'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']
  .map((e) => ({ name: `EEG ${e}-REF`, kind: 'eeg' }));
const chb = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
  'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2', 'FZ-CZ', 'CZ-PZ', 'T8-P8'].map((name) => ({ name, kind: 'eeg' }));
const hmc = ['EEG F4-M1', 'EEG C4-M1', 'EEG O2-M1', 'EEG C3-M2'].map((name) => ({ name, kind: 'eeg' }));

test('channel matching: referential, recorded bipolar (new temporal names), derived bipolar', () => {
  const p = channelPlan(ref19, headById('siena'));
  assert.ok(p.ok);
  assert.equal(p.sources[7].a, 7);       // T3
  const c = channelPlan(chb, headById('chbmit'));
  assert.ok(c.ok, c.missing.join());
  assert.equal(chb[c.sources[1].a].name, 'F7-T7');   // the head's F7-T3
  const d = channelPlan(ref19, headById('chbmit'));
  assert.ok(d.ok);
  assert.deepEqual([ref19[d.sources[0].a].name, ref19[d.sources[0].b].name], ['EEG Fp1-REF', 'EEG F7-REF']);
  const s = channelPlan(hmc, headById('hmc'));
  assert.ok(s.ok);
  assert.deepEqual(s.sources.map((x) => hmc[x.a].name), ['EEG F4-M1', 'EEG C4-M1', 'EEG O2-M1', 'EEG C3-M2']);
  assert.equal(channelPlan(chb, headById('siena')).ok, false);
  assert.equal(channelPlan([...ref19, { name: 'ECG', kind: 'ecg' }], headById('hms6')).ok, true);
  assert.equal(channelPlan([{ name: 'ECG FP1', kind: 'ecg' }], headById('hmc')).ok, false);
});

test('greyed reasons: encoder first, then electrodes', () => {
  const k40 = encoderById('xl-clin-40k'), xl = encoderById('xl-clin');
  assert.deepEqual(headAvailability(ref19, k40, headById('hms6')), { ok: false, why: 'not made for this encoder', kind: 'encoder' });
  assert.equal(headAvailability(chb, xl, headById('siena')).why, 'needs 19 electrodes');
  assert.equal(headAvailability(chb, xl, headById('hmc')).why, 'needs F4, C4, O2, C3');
  assert.ok(headAvailability(ref19, xl, headById('hmc')).ok);
  assert.equal(headAvailability(ref19, xl, headById('physionet_mi')).why, 'needs 64 electrodes');
  assert.equal(headAvailability(ref19.slice(0, 5), xl, headById('chbmit')).why, 'needs 16 bipolar pairs');
  assert.ok(headAvailability(chb, xl, headById('chbmit')).ok);
  assert.equal([...electrodesPresent(hmc)].sort().join(), 'C3,C4,F4,O2');
});

test('readList and assemble: each recorded channel read once, pairs subtracted', () => {
  const head = headById('chbmit');
  const rl = readList(ref19, channelPlan(ref19, head));
  assert.equal(new Set(rl.names).size, rl.names.length);
  const N = 3;
  const rows = new Float32Array(rl.names.length * N);
  rl.names.forEach((n, r) => { for (let i = 0; i < N; i++) rows[r * N + i] = r * 10 + i; });
  const x = assemble(rows, N, rl.sources);
  assert.equal(x.length, 16 * N);
  const s0 = rl.sources[0];
  assert.deepEqual(Array.from(x.slice(0, N)), [0, 1, 2].map((i) => (s0.a * 10 + i) - (s0.b * 10 + i)));
  const plain = assemble(rows, N, [{ a: 1, b: -1 }, { a: -1, b: -1 }]);
  assert.deepEqual(Array.from(plain), [10, 11, 12, 0, 0, 0]);
});

test('heads with the same window and channels share a pass', () => {
  assert.equal(passKey(headById('siena')), passKey(headById('hms6')));
  assert.equal(passKey(headById('siena')), passKey(headById('nmt_event')));
  assert.notEqual(passKey(headById('siena')), passKey(headById('adftd')));   // other order and 5 s
  assert.notEqual(passKey(headById('siena')), passKey(headById('chbmit')));
});

// ---------------------------------------------------------------------------- windows

test('hop: the finest of 2, 5, 10 s keeping at most 24 windows', () => {
  assert.equal(hopFor(30, 10), 2);
  assert.equal(hopFor(48, 10), 2);
  assert.equal(hopFor(120, 10), 5);
  assert.equal(hopFor(240, 10), 10);
  assert.equal(hopFor(3600, 10), 10);
  assert.equal(hopFor(120, 30), 6);
  assert.equal(hopFor(3600, 30), 30);
  assert.equal(hopFor(19, 4), 0.8);
  assert.equal(hopFor(20, 4), 2);
  assert.equal(hopFor(120, 10, 8), 10);
});

test('windows: centre inside the span, whole windows only', () => {
  assert.deepEqual(windowsFor(60, 180, 240, 10, 5), [55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 155, 160, 165, 170, 175]);
  assert.deepEqual(windowsFor(0, 30, 25, 10, 5), [0, 5, 10, 15]);
  assert.deepEqual(windowsFor(0, 240, 240, 10, 10).length, 24);
  assert.deepEqual(windowsFor(0, 5, 100, 30, 30), []);
  assert.deepEqual(centreOut([0, 5, 10, 15, 20], 10, 17.5), [10, 15, 5, 20, 0]);
  assert.deepEqual(chunkStarts([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]);
  assert.deepEqual(nearestFirst([[0], [10], [20], [30]], 10, 26).map((c) => c[0]), [20, 30, 10, 0]);
});

test('planRun: mixed window lengths are separate passes; shared heads one pass', () => {
  const heads = ['siena', 'hms6', 'hmc', 'adftd'].map(headById);
  const plan = planRun(heads, 'view', [0, 120], 3600);
  assert.equal(plan.length, 3);
  const p10 = plan.find((p) => p.window_s === 10);
  assert.deepEqual(p10.heads, ['siena', 'hms6']);
  assert.equal(p10.hop, 5);
  assert.equal(plan.find((p) => p.window_s === 30).hop, 6);
  assert.equal(plan.find((p) => p.window_s === 5).hop, 5);
  const rec = planRun([headById('hmc')], 'recording', [0, 100], 3600);
  assert.equal(rec[0].hop, 30);
  assert.equal(rec[0].starts.length, 120);
  assert.equal(describePlan(rec), '120 windows of 30 s');
  assert.equal(describePlan(planRun([headById('chbmit')], 'view', [60, 180], 240)), '25 windows, one every 5 s');
  assert.equal(describePlan([{ starts: [1, 2], window_s: 10, hop: 10 }, { starts: [1], window_s: 30, hop: 30 }]), '2 windows of 10 s and 1 of 30 s');
  assert.equal(fmtDuration(31), 'about 30 s');
  assert.equal(fmtDuration(172, false), '2 min 52 s');
  assert.equal(fmtDuration(185), 'about 3 min');
  assert.equal(windowRange(110, 120), '01:50–02:00');
});

// ---------------------------------------------------------------------------- results, expert, agreement

const emb = (v) => Float32Array.from([v, 0, 0]);
const parsedBin = parseHead(fakeHead(), null, 3);   // p1 = sigmoid((v - 1) / 2)

function setWith(starts, values, { hop = 10, head = headById('chbmit') } = {}) {
  const s = new PredictSet('k', { encoder: '110m', precision: 'int8', duration: 240 });
  starts.forEach((t, i) => s.put(passKey(head), head.window_s, t, hop, emb(values[i])));
  return s;
}
const seizureTrack = { id: 'a', kind: 'events', labels: ['seizure'], items: [{ t0: 96, t1: 136, label: 'seizure' }] };

test('expert track by concept and the expert class of a window', () => {
  const head = headById('chbmit');
  assert.equal(expertTrack(head, [{ kind: 'events', items: [{ label: 'artifact' }] }, seizureTrack]), seizureTrack);
  assert.equal(expertTrack(head, [{ kind: 'intervals', items: [{ t0: 0, t1: 1, label: 'FNSZ' }] }]).kind, 'intervals');
  assert.equal(expertTrack(head, [{ kind: 'events', items: [{ label: 'spike' }] }]), null);
  assert.equal(expertClass(head, seizureTrack, 100, 110), 1);
  assert.equal(expertClass(head, seizureTrack, 90, 100), 0);     // 4 s of 10: less than half
  assert.equal(expertClass(head, seizureTrack, 91, 101), 1);     // 5 s: half
  assert.equal(expertLabel(head, seizureTrack, 100, 110).text, 'seizure');
  const stages = { kind: 'stages', labels: ['W', 'R', 'N1', 'N2', 'N3'], items: [{ t0: 0, t1: 30, label: 'N3' }, { t0: 30, t1: 60, label: 'Sleep stage R' }] };
  const hmcHead = headById('hmc');
  assert.equal(expertTrack(hmcHead, [stages]), stages);
  assert.equal(hmcHead.classes[expertClass(hmcHead, stages, 0, 30)], 'N3');
  assert.equal(hmcHead.classes[expertClass(hmcHead, stages, 30, 60)], 'R');
  const votes = { kind: 'votes', labels: ['seizure', 'LPD', 'GPD', 'LRDA', 'GRDA', 'other'], items: [{ t0: 0, t1: 50, votes: [0, 3, 0, 1, 0, 2] }] };
  const hms6 = headById('hms6');
  assert.equal(expertTrack(hms6, [votes]), votes);
  assert.equal(hms6.classes[expertClass(hms6, votes, 10, 20)], 'lpd');
  assert.equal(expertLabel(hms6, votes, 10, 20).text, 'LPD 3');
  assert.equal(expertClass(hms6, votes, 46, 56), null);
  assert.equal(nmtType('sharp and slow wave (PZ)'), 'sharp_wave');
  assert.equal(nmtType('delta slow waves (FP1 FP2)'), 'delta_waves');
});

test('agreement counts: agree, model only, expert only; the mark moves them', () => {
  const head = headById('chbmit');
  // windows (start) 80..140 every 10; model high at 90..130 (sigmoid((9 - 1) / 2) = 0.98), low elsewhere
  const starts = [80, 90, 100, 110, 120, 130, 140];
  const vals = [-5, 9, -5, 9, 9, 9, 1.8];   // 1.8 -> p1 = 0.6
  const s = setWith(starts, vals);
  const g = agreement(s, head, parsedBin, seizureTrack, 0, 240, 0.5);
  // expert seizure (>= half of window inside 96..136): starts 91..131 -> 100, 110, 120, 130
  assert.deepEqual(g, { n: 7, compared: 7, agree: 4, modelOnly: 2, expertOnly: 1, differ: 3 });
  const g9 = agreement(s, head, parsedBin, seizureTrack, 0, 240, 0.9);
  assert.deepEqual([g9.agree, g9.modelOnly, g9.expertOnly], [5, 1, 1]);
  const view = agreement(s, head, parsedBin, seizureTrack, 100, 130);   // centres 105, 115, 125
  assert.equal(view.n, 3);
  const sm = summarise(s, head, parsedBin, 0, 240, 0.5);
  assert.equal(sm.n, 7);
  assert.equal(sm.above, 5);
});

test('cells: a finer hop wins where windows overlap', () => {
  const head = headById('chbmit');
  const s = setWith([0, 10, 20, 30], [0, 0, 0, 0], { hop: 10 });
  s.put(passKey(head), 10, 15, 5, emb(9));
  s.put(passKey(head), 10, 20, 5, emb(9));   // the same start read again at a finer hop
  const cells = s.cells(passKey(head));
  // window 10 (centre 15) stays: its centre is outside the finer cells; window 20 narrowed to the finer hop
  assert.deepEqual(cells.map((w) => [w.t0, w.hop]), [[0, 10], [10, 10], [15, 5], [20, 5], [30, 10]]);
  assert.equal(s.cellAt(passKey(head), 21).t0, 15);
  assert.equal(s.cellAt(passKey(head), 23).t0, 20);
  assert.equal(s.cellAt(passKey(head), 100), null);
  const r = predictReadout(s, head, parsedBin, 23);
  assert.equal(r.text, `seizure ${(1 / (1 + Math.exp(-4))).toFixed(2)}`);
});

test('stepping between marked stretches, only among read windows', () => {
  const head = headById('chbmit');
  const s = setWith([0, 10, 20, 30, 40, 50, 60], [-5, 9, 9, -5, -5, 9, -5]);
  const hs = [{ head, parsed: parsedBin, mark: 0.5 }];
  const a = stepMarked(s, hs, 0, 1);
  assert.deepEqual([a.t0, a.t1], [10, 30]);      // cells 15 +- 5 and 25 +- 5 join
  const b = stepMarked(s, hs, 20, 1);
  assert.deepEqual([b.t0, b.t1], [50, 60]);
  assert.equal(stepMarked(s, hs, 56, 1), null);
  const c = stepMarked(s, hs, 56, -1);
  assert.deepEqual([c.t0, c.t1], [10, 30]);
});

// ---------------------------------------------------------------------------- hash, colours, samples

test('hash round trip: pe, ph, pm, ps', () => {
  const st = decodeState('#ds=s&rec=r&pe=xl-clin.f16&ph=hmc,chbmit,nope&pm=chbmit:0.7,hmc:0.5,siena:0.3&ps=hmc');
  assert.equal(st.pe, 'xl-clin');
  assert.equal(st.pp, 'f16');
  assert.deepEqual(st.ph, ['chbmit', 'hmc']);     // registry order, unknown heads dropped
  assert.deepEqual(st.pm, { chbmit: 0.7, hmc: 0.5 });
  assert.deepEqual(st.ps, ['hmc']);
  assert.ok(st.predictSet);
  const h = encodeState(st);
  assert.match(h, /pe=xl-clin\.f16&ph=chbmit,hmc&pm=chbmit:0\.7&ps=hmc$/);   // a 0.5 mark is the default
  assert.deepEqual(decodeState('#' + h).ph, st.ph);
  assert.equal(decodeState('#pe=bogus').pe, '');
  assert.equal(decodeState('#ds=x').predictSet, false);
  assert.equal(encodeState(decodeState('#ds=x')), 'ds=x');
  assert.deepEqual(encodePredict({ pe: '110m', pp: 'int8', ph: [], pm: {}, ps: [] }), [['pe', '110m']]);
  assert.deepEqual(decodePredict({ ph: 'a,b,c,d,e,f,g' }).ph, []);
});

test('pinned concept colours: the same hue in expert and model lanes', () => {
  const pal = ['a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7', 'a8'];
  const tracks = [{ kind: 'events', labels: ['spike', 'LPD', 'seizure', 'artifact'], items: [] }];
  const c = assignColors(tracks, pal, {}, PINNED, normConcept);
  assert.equal(c.get('seizure'), 'a1');
  assert.equal(c.get('LPD'), 'a2');
  assert.equal(c.get('spike'), 'a3');      // the first colour not held by a concept these tracks name
  assert.equal(c.get('artifact'), 'a4');
  const plain = assignColors(tracks, pal, {});
  assert.deepEqual([...plain.values()], ['a1', 'a2', 'a3', 'a4']);   // without pins: as before
  assert.equal(normConcept('FNSZ'), 'seizure');
  assert.equal(normConcept('bckg'), 'other');
});

test('samples reply parses like a tile', () => {
  const header = { names: ['A', 'B'], units: ['uV', 'uV'], fs: 4, t0: 1.25, n: 3, channels: 2, duration_s: 10 };
  const r = parseSamples(makeTileBytes(header, [1, 2, 3, 4, 5, 6]));
  assert.deepEqual(r.header, header);
  assert.deepEqual(Array.from(r.data), [1, 2, 3, 4, 5, 6]);
  assert.throws(() => parseSamples(makeTileBytes({ ...header, n: 4 }, [1, 2, 3])), /shorter/);
});
