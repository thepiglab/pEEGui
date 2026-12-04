// The Model tab: choose an encoder and heads, download, run (on the view, a selection or the whole recording),
// read one window, read agreement with the expert's labels. Also the controller the canvas asks for its model
// lanes, strip rows, hover chip and keys (app.pred). Pure logic is in predict.js, the worker client in
// predict-engine.js, the drawing in plot.js.

import { h, textButton, sectionHeader, attachMenu, optionRow, checkRow } from './ui.js';
import { icon } from './icons.js';
import { formatHMS } from './util.js';
import { HeadCanvas, electrode } from './headmap.js';
import {
  ENCODERS, HEADS, LICENCE, PRECISIONS, MARKS, MAX_LANES, VIEW_CAP, VIEW_CAP_SLOW, DEFAULT_ENCODER, FAST_ENCODER,
  encoderById, headById, bundleOf, cardUrl, encKey, headAvailability, planRun, describePlan,
  fmtDuration, fmtMB, PredictSet, passKey, expertTrack, expertLabel, agreement, summarise, stepMarked,
  predictReadout, windowRange, argmax, electrodesPresent, STANDARD_19, isMarked,
} from './predict.js';
import { PredictEngine } from './predict-engine.js';

const STORE_KEY = 'eegview-predict';
const LRU_RECORDINGS = 4;
const LANE_H = { header: 14, binary: 22, pair: 22, stacked: 26, stages: 36 };
const STRIP_H = { binary: 16, pair: 16, stacked: 18, stages: 24 };
const DISCLAIMER = 'Research models. Not for clinical use.';
const PRIVACY = 'Kept in this browser. Nothing from your recording leaves this computer.';
const NOTES = [
  'An <b>encoder</b> is a model that has read a great deal of EEG. It turns each window of a recording (ten seconds, for most questions) into a summary: a list of numbers.',
  'A <b>head</b> is a small reader placed on that summary and trained for one question, such as “is this a seizure?” or “which sleep stage is this?”. One encoder can serve many heads.',
  'Each answer is a <b>probability</b>, from 0 to 1. It is the head’s own score for that window. Higher means the window looks more like the examples the head learnt from. It is not the chance that a doctor would agree, and it is not a diagnosis.',
  'Each head learnt from one collection of recordings, named in brackets. On EEG from other machines, ages or hospitals it can be wrong more often.',
  'Filled colour is the model. A thin outline or line is the expert’s label, where the recording has one. A dark line underneath marks windows where the two differ.',
  'The dashed line is the mark: bars above it count as “yes”. You can move it; the model’s numbers do not change.',
  'The model reads the recorded signal its own way (its own filters and electrodes), so the montage and filters on screen do not change what it says.',
  'Everything runs in this browser. The recording is not sent anywhere.',
  'These are research models. They are not for clinical use.',
];
const WHY_ONE_THREAD = 'This page was served without the two headers that let a browser use several threads. Start peegui normally, or ask whoever hosts it to send COOP and COEP.';

function loadStore() {
  try { return JSON.parse(localStorage.getItem(STORE_KEY) || '{}') || {}; } catch { return {}; }
}

export function buildPredict(app, { isVisible = () => true } = {}) {
  const stored = loadStore();
  const P = {
    encoder: encoderById(stored.encoder) ? stored.encoder : DEFAULT_ENCODER,
    precision: PRECISIONS.includes(stored.precision) ? stored.precision : 'int8',
    heads: Array.isArray(stored.heads) ? stored.heads.filter((id) => headById(id)).slice(0, MAX_LANES) : ['chbmit'],
    marks: stored.marks && typeof stored.marks === 'object' ? { ...stored.marks } : {},
    stripOff: [],
    scope: ['view', 'selection', 'recording'].includes(stored.scope) ? stored.scope : 'view',
    follow: !!stored.follow,
    notes: !!stored.notes,
    displayNoteSeen: !!stored.displayNoteSeen,
    speed: stored.speed && typeof stored.speed === 'object' ? { ...stored.speed } : {},
    mains: stored.mains && typeof stored.mains === 'object' ? { ...stored.mains } : {},
    rate: stored.rate && typeof stored.rate === 'object' ? { ...stored.rate } : {},
    model: 'none', caps: null, info: null, cached: {}, download: null, checkingSince: 0,
    error: null, pendingRun: null, lastRun: null, pin: null, showAll: false, capNote: -1e9, displayNote: -1e9,
    persistRefused: false, fromLink: false, laneOn: new Set(), parsed: new Map(), sets: new Map(), stale: null,
  };
  if (!Array.isArray(stored.heads)) P.heads = ['chbmit'];

  const engine = new PredictEngine({
    samples: (p, signal) => app.api.samples(p, signal),
    runtimeBase: new URL('runtime/', document.baseURI).href,
    onEvent: (type, m) => onEngine(type, m),
  });
  app.predictEngine = engine;

  function save() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify({
        encoder: P.encoder, precision: P.precision, heads: P.heads, marks: P.marks, scope: P.scope, follow: P.follow,
        notes: P.notes, displayNoteSeen: P.displayNoteSeen, speed: P.speed, mains: P.mains, rate: P.rate,
      }));
    } catch { /* private mode */ }
  }

  // ------------------------------------------------------------------ derived state
  const enc = () => encoderById(P.encoder);
  const curKey = () => encKey(P.encoder, P.precision);
  const recChannels = () => {
    const rec = app.rec;
    if (!rec) return null;
    const raw = rec.montages.find((m) => m.id === 'raw');
    return raw ? raw.channels : [];
  };
  const recKey = () => (app.rec && app.ds ? `${app.ds.id}|${app.rec.id}` : '');
  const mainsOf = () => {
    const lf = app.ds && app.ds.line_freq ? +app.ds.line_freq : app.rec && app.rec.line_freq ? +app.rec.line_freq : null;
    if (lf === 50 || lf === 60) return { hz: lf, given: true };
    const mine = app.ds ? (P.mains[recKey()] ?? P.mains[app.ds.id]) : null;   // the reader's choice, per recording
    return { hz: mine === 50 ? 50 : 60, given: false };
  };
  const setKey = () => `${curKey()}|${mainsOf().hz}`;
  const isReady = () => P.model === 'ready' && engine.loaded === bundleOf(enc(), P.precision).key;
  const markOf = (id) => (MARKS.includes(P.marks[id]) ? P.marks[id] : 0.5);
  const availability = () => {
    const rc = recChannels();
    return HEADS.map((hd) => ({ head: hd, ...headAvailability(rc, enc(), hd) }));
  };
  const shownHeads = () => {
    const rc = recChannels();
    if (!rc) return [];
    return HEADS.filter((hd) => P.heads.includes(hd.id) && headAvailability(rc, enc(), hd).ok);
  };

  /** The current recording's PredictSet for the chosen encoder (created on demand; LRU of recordings). */
  function currentSet(create = false) {
    const rk = recKey();
    if (!rk) return null;
    let byEnc = P.sets.get(rk);
    if (!byEnc) {
      if (!create) return null;
      byEnc = new Map();
      P.sets.set(rk, byEnc);
      while (P.sets.size > LRU_RECORDINGS) P.sets.delete(P.sets.keys().next().value);
    } else { P.sets.delete(rk); P.sets.set(rk, byEnc); }
    const k = setKey();
    let set = byEnc.get(k);
    if (!set && create) { set = new PredictSet(`${rk}|${k}`, { encoder: P.encoder, precision: P.precision, duration: app.rec.duration_s }); byEnc.set(k, set); }
    return set || null;
  }
  /** Results of another encoder (or precision, or mains) for this recording: drawn dimmed until a run. */
  function staleSet() {
    const byEnc = P.sets.get(recKey());
    if (!byEnc || !P.stale) return null;
    const s = byEnc.get(P.stale);
    return s && s.size ? s : null;
  }
  const lanesOn = () => {
    if (!app.rec || app.compact || !shownHeads().length) return false;
    const s = currentSet();
    return P.laneOn.has(recKey()) || !!(s && s.size) || !!staleSet();
  };

  // ------------------------------------------------------------------ engine events
  let refreshQueued = false;
  function soon() {
    app.invalidate();
    if (refreshQueued) return;
    refreshQueued = true;
    requestAnimationFrame(() => { refreshQueued = false; refresh(); });
  }
  function onEngine(type, m) {
    if (type === 'progress') {
      if (m.phase === 'download' || m.phase === 'cache') {
        const d = P.download || (P.download = { t0: performance.now(), got0: m.got });
        d.got = m.got; d.total = m.total; d.phase = m.phase;
        const el = (performance.now() - d.t0) / 1000;
        d.rate = el > 1 ? (m.got - d.got0) / el : 0;
        P.model = 'downloading';
      } else if (m.phase === 'verify' || m.phase === 'load') {
        if (P.model !== 'checking') P.checkingSince = performance.now();
        P.model = 'checking';
      }
      soon();
    } else if (type === 'ready') {
      P.model = 'ready'; P.info = m; P.download = null; P.error = null;
      P.cached[curKey()] = { done: true, got: bundleOf(enc(), P.precision).bytes };
      if (navigator.storage && navigator.storage.persist && !m.cached) {
        navigator.storage.persist().then((ok) => { P.persistRefused = !ok; soon(); }, () => {});
      }
      if (P.pendingRun) { const s = P.pendingRun; P.pendingRun = null; run(s); }
      soon();
    } else if (type === 'window') {
      if (m.ms != null && engine.speed) { P.speed[curKey()] = Math.round(engine.speed); }
      app.invalidate();
      soon();
    } else if (type === 'speed') {
      // saved with the next save()
    } else if (type === 'done') {
      // Estimates use the wall time per window of finished runs (reading, conditioning and the model together).
      if (m.n >= 3 && m.elapsed > 0) P.rate[curKey()] = m.elapsed / m.n;
      if (m.kind === 'view' || m.kind === 'selection') P.lastRun = { ...(P.lastRun || {}), elapsed: m.elapsed, done: true };
      if (m.kind === 'job') P.lastJob = { elapsed: m.elapsed, done: true, n: m.n };
      save();
      soon();
    } else if (type === 'error') {
      P.error = { where: m.where, message: m.message, oom: m.oom };
      soon();
    } else if (type === 'state') soon();
  }

  // ------------------------------------------------------------------ actions
  async function probe() {
    try {
      P.caps = P.caps || await engine.caps();
      if (!P.caps.wasm) { P.model = 'unsupported'; soon(); return; }
      const items = await engine.probe(ENCODERS.flatMap((e) => PRECISIONS.map((p) => bundleOf(e, p))));
      P.cached = items;
      soon();
    } catch (e) {
      P.caps = P.caps || { wasm: typeof WebAssembly === 'object', coi: self.crossOriginIsolated === true };
      soon();
    }
  }

  async function download() {
    if (P.model === 'unsupported') return;
    P.error = null;
    P.model = 'downloading';
    P.download = { t0: performance.now(), got0: (P.cached[curKey()] || {}).got || 0, got: (P.cached[curKey()] || {}).got || 0, total: bundleOf(enc(), P.precision).bytes };
    soon();
    try {
      await engine.load(bundleOf(enc(), P.precision));
    } catch (e) {
      P.download = null;
      if (e.aborted) { P.model = 'none'; await probe(); return; }
      P.model = 'error';
      P.error = { where: e.where === 'checksum' ? 'checksum' : 'download', message: e.message || String(e) };
      await probe();
      soon();
    }
  }
  function cancelDownload() { engine.abortDownload(); }

  async function removeModel() {
    engine.clear();
    await engine.remove(bundleOf(enc(), P.precision));
    P.model = 'none';
    await probe();
  }

  /** Load the chosen encoder from this browser when it is already here (never downloads by itself). */
  async function ensureLoaded() {
    if (isReady() || P.model === 'unsupported') return;
    const c = P.cached[curKey()];
    if (c && c.done && !engine.loading) await download();
  }

  function setEncoder(id, precision = P.precision) {
    if (id === P.encoder && precision === P.precision) return;
    const old = setKey();
    const had = currentSet();
    P.encoder = id; P.precision = precision; P.fromLink = false;
    if (had && had.size) P.stale = old;
    engine.clear();
    P.model = 'none'; P.error = null; P.pendingRun = null; P.lastRun = null;
    save(); app.saveHash();
    ensureLoaded();
    soon();
  }

  function toggleHead(id) {
    const hd = headById(id);
    const on = P.heads.includes(id);
    if (!on && P.heads.length >= MAX_LANES) { P.capNote = performance.now(); soon(); setTimeout(soon, 4100); return; }
    P.heads = on ? P.heads.filter((x) => x !== id) : HEADS.map((x) => x.id).filter((x) => x === id || P.heads.includes(x));
    void hd;
    save(); app.saveHash();
    if (!on && isReady() && lanesOn()) loadHeads().then(() => soon());
    soon();
  }

  async function loadHeads() {
    const e = enc();
    const ids = shownHeads().map((x) => x.id);
    const parents = shownHeads().map((x) => x.parent).filter(Boolean);
    const want = [...new Set([...ids, ...parents])].filter((id) => e.tasks.includes(id));
    let map = P.parsed.get(e.id);
    if (!map) { map = new Map(); P.parsed.set(e.id, map); }
    const missing = want.filter((id) => !map.has(id));
    if (!missing.length) return map;
    const got = await engine.heads(e, missing);
    for (const [k, v] of got) map.set(k, v);
    return map;
  }

  /** The windows a scope would read now: planRun passes for the heads shown. */
  function planFor(scope) {
    const rec = app.rec;
    if (!rec) return [];
    const heads = shownHeads();
    const withParents = [...heads];
    for (const hd of heads) if (hd.parent && !withParents.some((x) => x.id === hd.parent) && enc().tasks.includes(hd.parent)) {
      const ph = headById(hd.parent);
      if (passKey(ph) === passKey(hd)) withParents.push(ph);
    }
    const v = app.view.target;
    const range = scope === 'selection' && app.sel ? [app.sel.t0, app.sel.t1] : [v.t0, v.t0 + v.span];
    const sp = speedS();
    return planRun(heads, scope, range, rec.duration_s, { cap: sp > 5 ? VIEW_CAP_SLOW : VIEW_CAP });
  }
  const speedS = () => {
    if (P.rate[curKey()]) return P.rate[curKey()];
    const ms = engine.speed || P.speed[curKey()];
    if (ms) return ms / 1000;
    const r = enc().speed;
    return (r[0] + r[1]) / 2;
  };
  const measured = () => !!(engine.speed || P.speed[curKey()]);
  const unread = (plan) => plan.reduce((n, p) => {
    const s = currentSet();
    return n + p.starts.filter((x) => !(s && s.has(p.key, x))).length;
  }, 0);

  async function run(scope = P.scope) {
    if (!app.rec || !shownHeads().length) return;
    if (scope === 'selection' && !app.sel) scope = 'view';
    if (!isReady()) {
      P.pendingRun = scope;
      const c = P.cached[curKey()];
      if (P.model !== 'downloading' && P.model !== 'checking' && c && c.done) ensureLoaded();
      soon();
      return;
    }
    P.error = null;
    try { await loadHeads(); } catch (e) { P.error = { where: 'heads', message: e.message }; soon(); return; }
    const set = currentSet(true);
    P.laneOn.add(recKey());
    P.stale = null;
    const plan = planFor(scope);
    const all = plan.every((p) => p.starts.every((s) => set.has(p.key, s)));
    const ctx = { set, ds: app.ds.id, rec: app.rec.id, fs: app.rec.fs, duration: app.rec.duration_s, recChannels: recChannels(), notch: mainsOf().hz };
    const v = app.view.target;
    const centre = v.t0 + v.span / 2;
    const kind = scope === 'recording' ? 'job' : 'view';
    const n = engine.run(ctx, plan, kind, { headOf: headById, force: all && scope !== 'recording', centre: scope === 'selection' ? null : centre });
    const text = describePlan(plan);
    if (kind === 'view') P.lastRun = { scope, text, n, est: n * speedS(), done: n === 0, elapsed: 0 };
    else P.lastJob = { n, done: n === 0 };
    app.saveHash();
    soon();
  }
  function stopJob() { engine.stopJob(); soon(); }

  function setScope(s) { P.scope = s; save(); soon(); }
  function setMark(id, v) { P.marks[id] = v; if (v === 0.5) delete P.marks[id]; save(); app.saveHash(); app.invalidate(); soon(); }

  // ------------------------------------------------------------------ the panel DOM
  const encBtn = h('button', { type: 'button', class: 'ds-btn pd-enc' }, h('span', { class: 'ds-name' }), h('span', { class: 'ds-where' }), h('span', { class: 'mb-chev', html: icon('chevronDown') }));
  attachMenu(encBtn, app.ui.popover, (close) => encoderMenu(close), { align: 'left', width: 320 });

  const blocks = {
    intro: h('div', { class: 'pd-empty' }),
    head: h('div', { class: 'pd-top' }),
    lines: h('div', { class: 'pd-lines' }),
    rec: h('div', {}),
    predict: h('div', {}),
    run: h('div', {}),
    win: h('div', {}),
    agree: h('div', {}),
    foot: h('div', { class: 'pd-foot' }),
    tokens: h('div', { class: 'pd-tokens' }),
  };
  const pad = h('div', { class: 'pad' }, blocks.intro, blocks.head, blocks.lines, blocks.rec, blocks.predict, blocks.run, blocks.win, blocks.agree, blocks.foot, blocks.tokens);
  const el = h('section', { class: 'sec sec-predict' }, pad);
  blocks.head.append(encBtn);

  // "What these mean" (the Measures pattern)
  const notes = h('div', { class: 'ms-notes' + (P.notes ? ' open' : '') }, h('div', { class: 'ms-notes-in' }, ...NOTES.map((t, i) => h('p', { html: `${i + 1}. ${t}` }))));
  const notesBtn = textButton('What these mean', () => {
    P.notes = !P.notes; notes.classList.toggle('open', P.notes); notesBtn.setAttribute('aria-expanded', String(P.notes)); save();
  }, 'ms-notes-btn');
  notesBtn.setAttribute('aria-expanded', String(P.notes));
  blocks.foot.append(notesBtn, notes);

  const memo = new Map();
  function put(name, sig, build) {
    if (memo.get(name) === sig) return;
    memo.set(name, sig);
    blocks[name].replaceChildren(...[build()].flat().filter(Boolean));
  }

  function sizeOf(e, prec = P.precision) { return fmtMB(e.files[prec].bytes); }
  function stateText(e, prec = P.precision) {
    const c = P.cached[encKey(e.id, prec)] || {};
    if (c.done) return 'on this computer';
    if (P.model === 'downloading' && e.id === P.encoder && prec === P.precision && P.download && P.download.total) return `${Math.floor(100 * P.download.got / P.download.total)} %`;
    return sizeOf(e, prec);
  }

  function encoderMenu(close) {
    const menu = h('div', { class: 'menu pd-encmenu', role: 'menu' });
    for (const e of ENCODERS) {
      const sel = e.id === P.encoder;
      const b = h('button', { type: 'button', class: `mi${sel ? ' sel' : ''}`, role: 'menuitemradio', 'aria-checked': String(sel), 'data-item': '' },
        h('span', { class: 'mi-check', html: sel ? icon('check') : '' }),
        h('span', { class: 'mi-text' }, h('span', { class: 'mi-label', text: e.name }), h('span', { class: 'mi-sub', text: subLine(e) })),
        h('span', { class: 'mi-meta num', text: stateText(e) }));
      b.onclick = () => { setEncoder(e.id); close(); };
      menu.append(b);
    }
    menu.append(h('div', { class: 'menu-sep' }));
    const prec = optionRow('Precision', [{ value: 'int8', label: 'Compact' }, { value: 'f16', label: 'Full' }], P.precision, (v) => { setEncoder(P.encoder, v); close(); });
    prec.title = `Compact: ${sizeOf(enc(), 'int8')} · Full: ${sizeOf(enc(), 'f16')}`;
    menu.append(h('div', { class: 'menu-group' }, prec));
    const card = h('a', { class: 'mi', 'data-item': '', href: cardUrl(enc()), target: '_blank', rel: 'noopener' },
      h('span', { class: 'mi-check' }), h('span', { class: 'mi-text' }, h('span', { class: 'mi-label', text: 'Model card and licence ↗' })));
    menu.append(card);
    const c = P.cached[curKey()] || {};
    if (c.done || c.got) {
      const rm = h('button', { type: 'button', class: 'mi', 'data-item': '' }, h('span', { class: 'mi-check' }),
        h('span', { class: 'mi-text' }, h('span', { class: 'mi-label', text: 'Remove from this computer' })));
      rm.onclick = () => { close(); removeModel(); };
      menu.append(rm);
    }
    return menu;
  }
  function subLine(e) {
    const ms = P.speed[encKey(e.id, P.precision)];
    return ms ? e.sub.replace(/about [\d.]+ to [\d.]+ s a window/, `about ${fmtSpeed(ms)} a window`) : e.sub;
  }
  const fmtSpeed = (ms) => (ms < 10000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms / 1000)} s`);

  function speedLine() {
    const ms = engine.speed || P.speed[curKey()];
    const e = enc();
    return ms ? `about ${fmtSpeed(ms)} a window` : `about ${e.speed[0]} to ${e.speed[1]} s a window`;
  }

  // ------------------------------------------------------------------ rendering
  function refresh() {
    const e = enc();
    const c = P.cached[curKey()] || {};
    const here = !!c.done;
    encBtn.querySelector('.ds-name').textContent = e.name;
    encBtn.querySelector('.ds-where').textContent = `· ${sizeOf(e)}`;
    if (app.compact) { renderCompact(); return; }
    for (const k of ['rec', 'predict', 'run', 'win', 'agree']) blocks[k].classList.remove('hidden');
    blocks.foot.classList.remove('hidden');
    const firstUse = isFirstUse();
    put('intro', `${firstUse}`, () => firstUse ? [
      h('p', { class: 'lead', text: 'See what an EEG model makes of this recording.' }),
      h('p', { text: 'An encoder reads ten seconds of EEG at a time and turns it into a summary. A head is a small reader trained for one question, such as “is this a seizure?”. Each answer is a number from 0 to 1.' }),
    ] : []);
    blocks.intro.classList.toggle('hidden', !firstUse);
    renderLines();
    if (!app.rec) {
      put('rec', 'none', () => h('p', { class: 'pd-line pd-norec', text: 'Open a recording to run a model on it.' }));
      for (const k of ['predict', 'run', 'win', 'agree']) { blocks[k].replaceChildren(); memo.delete(k); }
      return;
    }
    renderRecording();
    renderPredict();
    renderRun();
    renderWindow(true);
    renderAgree();
  }

  function renderCompact() {
    put('intro', 'compact', () => []);
    put('lines', 'compact', () => [h('div', { class: 'pd-disc', text: DISCLAIMER }), h('p', { class: 'pd-line', text: 'Predictions need a wider window.' })]);
    for (const k of ['rec', 'predict', 'run', 'win', 'agree']) { blocks[k].replaceChildren(); memo.delete(k); blocks[k].classList.add('hidden'); }
    blocks.foot.classList.add('hidden');
  }

  function isFirstUse() {
    const c = P.cached[curKey()] || {};
    return !c.done && P.model !== 'ready' && P.model !== 'downloading' && P.model !== 'checking' && !P.fromLink;
  }
  function renderLines() {
    const firstUse = isFirstUse();
    const e = enc();
    const c = P.cached[curKey()] || {};
    const d = P.download;
    const now = performance.now();
    if (d) {
      const total = d.total || bundleOf(e, P.precision).bytes;
      const pct = Math.floor(100 * d.got / total);
      const eta = d.rate > 0 ? (total - d.got) / d.rate : null;
      dlBar.style.width = `${pct}%`;
      dlText.textContent = `${Math.round(d.got / 1e6)} of ${fmtMB(total)} · ${pct} %${eta != null && d.phase !== 'cache' ? ` · ${fmtDuration(eta)} left` : ''} · `;
    }
    const sig = JSON.stringify([P.model, firstUse, c.done, P.model === 'downloading' ? 0 : c.got, d && d.phase, P.error, P.caps && P.caps.coi, engine.speed, P.persistRefused, P.encoder, P.precision, P.pendingRun, P.fromLink, P.heads, P.stale, now - P.displayNote < 6000, P.model === 'checking' && now - P.checkingSince > 350]);
    put('lines', sig, () => {
      const out = [];
      const disc = h('div', { class: 'pd-disc', text: DISCLAIMER });
      if (P.model === 'unsupported') {
        out.push(h('div', { class: 'pd-line', text: 'This browser cannot run the models: it lacks WebAssembly. A current Chrome, Edge, Firefox or Safari can.' }), disc);
        return out;
      }
      if (P.model === 'downloading' && d) {
        out.push(h('div', { class: 'pd-line', text: d.phase === 'cache' ? 'Reading the model from this browser' : 'Downloading from Hugging Face' }));
        out.push(h('div', { class: 'pd-prog', style: 'margin-top:8px' }, dlBar));
        out.push(h('div', { class: 'pd-status num' }, dlText, textButton('Cancel', cancelDownload)));
        out.push(disc);
        return out;
      }
      if (P.model === 'checking') {
        if (now - P.checkingSince > 350) out.push(h('div', { class: 'pd-line', text: 'Checking the download' }));
        else setTimeout(soon, 380);
        out.push(disc);
        return out;
      }
      const ready = isReady() || c.done;
      if (ready) {
        out.push(h('div', { class: 'pd-line', text: `On this computer · ${speedLine()}` }));
        if (P.caps && !P.caps.coi) {
          const why = textButton('Why', () => app.ui.popover.open(why, h('div', { class: 'menu pd-why' }, h('p', { text: WHY_ONE_THREAD })), { align: 'left', width: 300 }));
          out.push(h('div', { class: 'pd-line' }, 'Running on one thread, so it is slow here. ', why));
        }
        if (now - P.displayNote < 6000) out.push(h('div', { class: 'pd-line', text: 'Predictions do not change with the montage or filters. The model reads the recording its own way.' }));
        if (P.persistRefused) out.push(h('div', { class: 'pd-line', text: 'This browser may clear the download when it runs short of space.' }));
        out.push(disc);
      } else {
        if (P.fromLink && P.heads.length) {
          const names = shownHeadsAny().map((x) => x.name);
          out.push(h('p', { class: 'pd-line pd-link', text: `This link shows ${joinAnd(names)} from the ${e.name} encoder. Download it to see the same.` }));
        }
        if (firstUse) out.push(h('div', { class: 'pd-line', text: e.lead }));
        if (staleSet()) out.push(h('div', { class: 'pd-line', text: staleText(staleSet()) }));
        out.push(disc);
        const big = e.files[P.precision].bytes > 500e6;
        out.push(h('div', { class: 'pd-dl', style: 'margin-top:10px' }, h('button', { type: 'button', class: 'obtn', text: `Download · ${sizeOf(e)}`, onclick: download })));
        if (big) out.push(h('div', { class: 'pd-status', text: 'Large: about 2 min on a fast connection' }));
        const lic = textButton('Model card and licence', () => app.ui.popover.open(lic, licenceCard(), { align: 'left', width: 300 }), 'pd-lic');
        out.push(h('div', { class: 'pd-status' }, PRIVACY, h('br'), lic));
      }
      if (P.error && (P.error.where === 'download' || P.error.where === 'checksum')) {
        const kept = c.got ? ` ${Math.round(c.got / 1e6)} MB are kept.` : '';
        const reason = /fetch|network|Failed|connection|HTTP 0/i.test(P.error.message) ? 'no connection' : P.error.message;
        out.push(P.error.where === 'checksum'
          ? h('div', { class: 'pd-status' }, h('span', { class: 'pd-err' }), 'The download does not match the published file, so it was not used. ', textButton('Download again', download))
          : h('div', { class: 'pd-status' }, h('span', { class: 'pd-err' }), `The download did not finish: ${reason}.${kept} `, textButton('Resume', download)));
      }
      return out;
    });
  }
  const joinAnd = (xs) => (xs.length <= 1 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`);
  const shownHeadsAny = () => HEADS.filter((x) => P.heads.includes(x.id));

  function licenceCard() {
    return h('div', { class: 'menu pd-why' }, h('p', { text: LICENCE.summary + ' ' }),
      h('p', {}, h('a', { href: cardUrl(enc()), target: '_blank', rel: 'noopener', text: 'Full text and model card on Hugging Face ↗' })));
  }

  function renderRecording() {
    const av = availability();
    const none = av.every((a) => !a.ok);
    const byElectrodes = av.filter((a) => a.kind === 'electrodes');
    const show = none && byElectrodes.length && byElectrodes.length === av.filter((a) => !a.ok && a.kind !== 'encoder').length;
    put('rec', `${recKey()}|${P.encoder}|${show}`, () => {
      if (!show) return [];
      const have = electrodesPresent(recChannels());
      const n = STANDARD_19.filter((x) => have.has(x)).length;
      let closest = null, cm = Infinity;
      for (const a of byElectrodes) { const m = (a.missing || []).length; if (m < cm) { cm = m; closest = a.head; } }
      const cv = h('canvas', { class: 'pd-headmap', 'aria-label': 'Electrodes in this recording' });
      const hc = new HeadCanvas(cv);
      requestAnimationFrame(() => {
        hc.resize(96);
        const electrodes = STANDARD_19.map((x) => { const p = electrode(x); return p ? { ...p, used: have.has(x), hollow: !have.has(x) } : null; }).filter(Boolean);
        hc.set({ pal: app.pal, electrodes, lines: [], map: null, highlight: new Set(), labels: false });
      });
      const needs = closest ? closest.channels.filter((x) => x !== '<unk>') : [];
      const list = needs.length <= 6 ? joinAnd(needs.map((x) => x.replace(/^FP/, 'Fp').replace(/Z$/, 'z'))) : `${needs.length} electrodes`;
      return [sectionHeader('This recording'),
        h('div', { class: 'pd-need' }, cv, h('div', {}, h('div', { text: `${n} of the 19 standard electrodes are here.` }),
          h('div', { text: `No head can read this recording.${closest ? ` ${closest.name} comes closest: it needs ${list}.` : ''}` })))];
    });
  }

  function swatch(hd) {
    const toks = hd.kind === 'binary' ? [hd.tokens[1]] : hd.kind === 'stages' ? ['--s-w', '--s-n1', '--s-n2', '--s-n3', '--s-r'] : hd.tokens.filter((_, i) => i !== hd.noneClass);
    return h('span', { class: 'pd-sw' }, ...toks.map((t) => h('i', { style: `background:var(${t});width:${10 / toks.length}px` })));
  }

  function renderPredict() {
    const av = availability();
    const e = enc();
    const ok = av.filter((a) => a.ok);
    // Greyed rows: the heads that could run with this encoder first, then the closest (fewest electrodes missing).
    const grey = av.filter((a) => !a.ok).sort((x, y) => (x.kind === 'encoder') - (y.kind === 'encoder')
      || ((x.missing || []).length - (y.missing || []).length) || HEADS.indexOf(x.head) - HEADS.indexOf(y.head));
    const ticked = av.filter((a) => a.ok && P.heads.includes(a.head.id)).length;
    const capOn = performance.now() - P.capNote < 4000;
    const sig = JSON.stringify([recKey(), P.encoder, P.heads, P.showAll, capOn, av.map((a) => a.why)]);
    put('predict', sig, () => {
      const row = (a) => {
        const on = P.heads.includes(a.head.id) && a.ok;
        const b = h('button', { type: 'button', class: 'pd-task', role: 'checkbox', 'aria-checked': String(on), 'aria-disabled': a.ok ? null : 'true',
          title: a.ok ? `${a.head.name}: a head trained on ${a.head.trainedOn}, reading the ${e.name} encoder. Research model.` : `${a.head.name}: ${a.why}` },
        h('span', { class: 'cr-check', html: icon('check') }), a.ok ? swatch(a.head) : h('span'),
        h('span', { class: 'pd-name', text: a.head.name }),
        h('span', { class: 'pd-meta', text: a.ok ? `${a.head.window_s} s` : a.why }));
        if (a.ok) b.onclick = () => toggleHead(a.head.id);
        return b;
      };
      let rows, more = null;
      const all = [...ok, ...grey];
      if (P.showAll) {
        rows = all;
        more = h('div', { class: 'pd-more' }, textButton('Fewer', () => { P.showAll = false; soon(); }));
      } else if (grey.length > 5) {
        rows = ok;
        const elec = grey.every((a) => a.kind === 'electrodes');
        more = h('div', { class: 'pd-more' }, `${grey.length} more ${elec ? 'need electrodes this recording does not have' : 'cannot run on this recording with this encoder'} · `, textButton('Show', () => { P.showAll = true; soon(); }));
        if (!ok.length) { rows = grey.slice(0, 3); more = h('div', { class: 'pd-more' }, textButton(`${all.length - 3} more`, () => { P.showAll = true; soon(); })); }
      } else {
        rows = all.slice(0, 5);
        if (all.length > 5) more = h('div', { class: 'pd-more' }, textButton(`${all.length - 5} more`, () => { P.showAll = true; soon(); }));
      }
      return [sectionHeader('Predict', h('span', { class: 'sh-dot num', text: `${ticked} of ${e.tasks.length}` })),
        h('div', { class: 'pd-tasks' }, ...rows.map(row)), more,
        capOn ? h('div', { class: 'pd-more', text: 'Five lanes at most. Untick one first.' }) : null];
    });
  }

  /** Keyed parts of a block: a part is rebuilt only when its signature changes, so buttons stay put while a run
   * updates the lines around them (a rebuilt button would lose a click in progress). */
  const partMemo = new Map();
  function putParts(name, parts) {
    let m = partMemo.get(name);
    if (!m) { m = new Map(); partMemo.set(name, m); }
    const nodes = [];
    for (const p of parts) {
      let e = m.get(p.key);
      if (!e || e.sig !== p.sig) {
        const node = h('div', { class: 'pd-part' }, ...[p.build()].flat().filter(Boolean));
        e = { sig: p.sig, node };
        m.set(p.key, e);
      }
      nodes.push(e.node);
    }
    for (const k of [...m.keys()]) if (!parts.some((p) => p.key === k)) m.delete(k);
    const el = blocks[name];
    const same = el.children.length === nodes.length && nodes.every((n, i) => el.children[i] === n);
    if (!same) el.replaceChildren(...nodes);
    memo.delete(name);
  }
  const jobCount = h('span', { class: 'pd-line num' });
  const dlBar = h('i'), dlText = h('span');
  const jobBar = h('i');

  function renderRun() {
    const heads = shownHeads();
    const ready = isReady();
    const c = P.cached[curKey()] || {};
    const offered = ready || c.done || P.model === 'downloading' || P.model === 'checking';
    if (!heads.length || !offered) { putParts('run', []); return; }
    const job = engine.runs.job;
    const jobBusy = engine.jobBusy;
    const scope = P.scope === 'selection' && !app.sel ? 'view' : P.scope;
    const plan = planFor(scope);
    const n = plan.reduce((a, p) => a + p.starts.length, 0);
    const left = unread(plan);
    const sp = speedS();
    const est = (left || n) * sp;
    const set = currentSet();
    const mains = mainsOf();
    const oneThread = P.caps && !P.caps.coi;
    const followOk = ready && !oneThread && n * sp < 10;
    const viewRun = engine.runs.view;
    const lr = P.lastRun;
    let label;
    if (scope === 'recording') {
      if (jobBusy) label = 'Stop';
      else if (left === 0 && n) label = 'Run again';
      else if (left < n && set && set.size) label = `Continue \u00b7 ${left} left`;
      else label = 'Run on recording';
    } else label = left === 0 && n ? 'Run again' : scope === 'selection' ? 'Run on selection' : 'Run on view';
    const disabled = !n || (!!P.pendingRun && !ready);
    if (job) {
      jobCount.textContent = `${job.done} of ${job.n} windows`;
      jobBar.style.width = `${job.n ? (100 * job.done / job.n).toFixed(1) : 0}%`;
    }
    const parts = [];
    parts.push({ key: 'scope', sig: `${P.scope}|${!!app.sel}`, build: () => {
      const opts = h('div', { class: 'or-opts' }, ...['view', 'selection', 'recording'].map((sc) => {
        const b = h('button', { type: 'button', class: `or-opt${sc === P.scope ? ' sel' : ''}`, role: 'radio', 'aria-checked': String(sc === P.scope), text: sc[0].toUpperCase() + sc.slice(1) });
        if (sc === 'selection' && !app.sel) { b.disabled = true; b.title = 'Shift-drag across the traces to select a stretch'; }
        b.onclick = () => setScope(sc);
        return b;
      }));
      return [sectionHeader('Run'), h('div', { class: 'pd-scope' }, h('span', { class: 'or-label', text: 'Run on' }), opts)];
    } });
    parts.push({ key: 'row', sig: JSON.stringify([label, disabled, jobBusy && !!job, scope === 'recording', P.follow, followOk, ready, oneThread]), build: () => {
      const runRow = h('div', { class: 'pd-run' });
      const btn = h('button', { type: 'button', class: 'obtn', text: label });
      btn.disabled = disabled;
      btn.onclick = () => (label === 'Stop' ? stopJob() : run(scope));
      runRow.append(btn);
      if (jobBusy && job) runRow.append(jobCount);
      else if (scope !== 'recording') {
        const fol = checkRow('Follow view', P.follow && followOk, (val) => { P.follow = val; save(); soon(); });
        fol.setDisabled(!followOk);
        if (!followOk && ready && !oneThread) fol.title = 'Too slow to follow at this page length';
        runRow.append(fol);
      }
      return runRow;
    } });
    // status
    if (jobBusy && job) {
      parts.push({ key: 'prog', sig: 'prog', build: () => h('div', { class: 'pd-prog' }, jobBar) });
      const rem = (job.n - job.done) * sp;
      let text = 'Nearest the view first', sw = null;
      if (job.done >= 3 || measured()) {
        text = rem > 1800 ? `${cap(fmtDuration(rem))} \u00b7 it keeps going while you read, and stops if you close the tab` : `${cap(fmtDuration(rem))} left \u00b7 nearest the view first`;
        if (rem > 600 && P.encoder !== FAST_ENCODER) sw = fmtDuration((job.n - job.done) * ((P.rate[encKey(FAST_ENCODER, 'int8')] || 0.7)));
      }
      parts.push({ key: 'status', sig: `job|${text}|${sw}`, build: () => {
        const st = h('div', { class: 'pd-status', text });
        if (sw) st.append(h('br'), `The 6M encoder would take ${sw}. `, textButton('Switch', () => { stopJob(); setEncoder(FAST_ENCODER, 'int8'); }));
        return st;
      } });
    } else if (P.error && (P.error.where === 'run' || P.error.where === 'heads')) {
      parts.push({ key: 'status', sig: `err|${JSON.stringify(P.error)}`, build: () => {
        const st = h('div', { class: 'pd-status' }, h('span', { class: 'pd-err' }));
        if (P.error.where === 'heads') st.append('The heads could not be fetched. ', textButton('Try again', () => run(scope)));
        else {
          st.append(`The model stopped: ${P.error.oom ? 'this browser ran out of memory' : P.error.message}. `, textButton('Try again', () => run(scope)));
          if (P.error.oom && P.encoder !== FAST_ENCODER) st.append(h('br'), 'The 6M encoder needs far less.');
        }
        return st;
      } });
    } else {
      let text = '', sw = null;
      if (!ready && (P.model === 'downloading' || P.model === 'checking') && P.pendingRun) text = 'Starts when the download ends. You can keep reading the EEG.';
      else if (viewRun) text = `${lr ? lr.text : describePlan(plan)} \u00b7 ${Math.min(viewRun.done, viewRun.n)} of ${viewRun.n} read`;
      else if (lr && lr.done && lr.elapsed && lr.scope === scope && left === 0) text = `${lr.text} \u00b7 done in ${fmtDuration(lr.elapsed, false)}`;
      else if (scope === 'recording' && P.lastJob && P.lastJob.done && P.lastJob.elapsed && left === 0) text = `${describePlan(plan)} \u00b7 done in ${fmtDuration(P.lastJob.elapsed, false)}`;
      else if (n) {
        text = `${describePlan(plan)} \u00b7 ${fmtDuration(est)}`;
        if (scope === 'recording' && est > 1800) text += ' \u00b7 it keeps going while you read, and stops if you close the tab';
        if (scope === 'recording' && est > 600 && P.encoder !== FAST_ENCODER) sw = fmtDuration(left * (P.rate[encKey(FAST_ENCODER, 'int8')] || 0.7));
      } else text = 'No whole window in this stretch.';
      parts.push({ key: 'status', sig: `st|${text}|${sw}`, build: () => {
        const st = h('div', { class: 'pd-status num', text });
        if (sw) st.append(h('br'), `The 6M encoder would take ${sw}. `, textButton('Switch', () => setEncoder(FAST_ENCODER, 'int8')));
        return st;
      } });
    }
    const stale = staleSet();
    if (stale) {
      const text = staleText(stale, mains);
      parts.push({ key: 'stale', sig: text, build: () => h('div', { class: 'pd-status', text }) });
    }
    // The notch: from the dataset's mains frequency, else 60 Hz (and the reader can say 50).
    parts.push({ key: 'mains', sig: JSON.stringify(mains), build: () => {
      const other = mains.hz === 60 ? 50 : 60;
      const ml = h('div', { class: 'pd-status pd-mains' }, mains.given ? `Notch at ${mains.hz} Hz, the dataset\u2019s mains.` : `Notch at ${mains.hz} Hz: the dataset gives no mains frequency. `);
      if (!mains.given) ml.append(textButton(`Use ${other} Hz`, () => setMains(other)));
      return ml;
    } });
    putParts('run', parts);
  }
  const cap = (s) => s[0].toUpperCase() + s.slice(1);
  function staleText(stale, mains = mainsOf()) {
    const old = encoderById(stale.encoder);
    const oldHz = +String(P.stale).split('|')[1];
    const precName = (p) => (p === 'f16' ? 'full precision' : 'compact');
    return stale.encoder !== P.encoder ? `These were read with ${old ? old.name : 'another encoder'}. Run again to read them with ${enc().name}.`
      : stale.precision !== P.precision ? `These were read with ${enc().name} at ${precName(stale.precision)}. Run again to read them at ${precName(P.precision)}.`
        : `These were read with the notch at ${oldHz} Hz. Run again to read them at ${mains.hz} Hz.`;
  }
  function setMains(hz) {
    if (!app.ds) return;
    const had = currentSet();
    const old = setKey();
    P.mains[recKey()] = hz;
    if (had && had.size) P.stale = old;
    engine.clear();
    save(); soon();
  }

  // --- Window / Selection block (live with the cursor)
  function windowTime() {
    if (P.pin) return { t: P.pin.t, pinned: true };
    const t = app.cursorTime ? app.cursorTime() : null;
    if (t != null) return { t, pinned: false };
    const v = app.view.target;
    return { t: v.t0 + v.span / 2, pinned: false };
  }
  function shownItems() {
    const e = enc();
    const map = P.parsed.get(e.id);
    return shownHeads().map((hd) => ({ head: hd, parsed: map ? map.get(hd.id) : null, mark: markOf(hd.id), track: expertTrack(hd, app.ann.tracks) }));
  }

  function renderWindow(force = false) {
    const set = currentSet();
    const items = shownItems();
    if (!items.length || !app.rec || !lanesOn()) { put('win', 'none', () => []); return; }
    if (app.sel) { renderSelection(set, items); return; }
    const { t, pinned } = windowTime();
    const reads = items.map((it) => predictReadout(set, it.head, it.parsed, t, it.mark));
    const first = reads.find(Boolean);
    const sig = JSON.stringify([pinned, first && first.win.t0, reads.map((r) => r && r.win.t0), items.map((i) => i.mark), set ? set.version : -1, !!app.sel]) + (force ? '' : '');
    put('win', sig, () => {
      if (!first) {
        const runBtn = textButton('Run on view', () => run('view'));
        return [sectionHeader('Window'), h('p', { class: 'pd-line' }, 'Not read yet. ', runBtn)];
      }
      const w0 = first.win.t0, w1 = first.win.t0 + first.window_s;
      const right = h('span', { class: 'sh-dot num', text: `${formatHMS(w0)} – ${formatHMS(w1)}${pinned ? ' · pinned' : ''}` });
      const head = sectionHeader('Window', right, pinned ? textButton('Unpin', () => unpin()) : null);
      const out = [head];
      items.forEach((it, i) => {
        const r = reads[i];
        const hd = it.head;
        const ex = r && it.track ? expertLabel(hd, it.track, r.win.t0, r.win.t0 + r.window_s) : null;
        let xText = '', differ = false;
        if (ex) {
          const pr = it.parsed ? currentSet().probs(r.win, hd.id, it.parsed) : null;
          const m = pr ? (hd.kind === 'binary' ? (pr[1] >= it.mark ? 1 : 0) : argmax(pr)) : null;
          differ = m != null && m !== ex.cls;
          xText = ex.votes ? `expert votes: ${ex.text}` : `expert: ${ex.text}${differ && hd.kind !== 'binary' ? ' · differs' : ''}`;
        }
        out.push(h('div', { class: 'pd-head' }, h('span', { text: hd.name }), xText ? h('span', { class: `x${differ && hd.kind !== 'binary' ? ' differ' : ''}`, text: xText }) : null));
        if (!r) { out.push(h('div', { class: 'pd-line', text: 'Not read here yet' })); return; }
        const pr = currentSet().probs(r.win, hd.id, it.parsed);
        const top = argmax(pr);
        const classes = hd.kind === 'binary' ? [1] : hd.classes.map((_, k) => k);
        out.push(h('div', { class: 'pd-bars' }, ...classes.map((k) => bar(hd, k, pr[k], hd.kind === 'binary' ? pr[1] >= it.mark : k === top, hd.kind === 'binary' ? it.mark : null))));
        if (hd.kind === 'binary') {
          const mr = optionRow('Mark above', MARKS.map((x) => ({ value: x, label: String(x) })), it.mark, (v) => setMark(hd.id, v));
          mr.classList.add('pd-mark');
          out.push(mr);
        }
      });
      return out;
    });
  }
  function bar(hd, k, p, top, mark) {
    return h('div', { class: `pd-bar-row${top ? ' top' : ''}` },
      h('span', { class: 'dot', style: `background:var(${hd.tokens[k]})` }),
      h('span', { class: 'lbl', text: hd.labels[k] }),
      h('span', { class: 'pd-bar' }, h('i', { style: `width:${(p * 100).toFixed(1)}%;background:var(${hd.tokens[k]})` }), mark != null ? h('b', { style: `left:${mark * 100}%` }) : null),
      h('span', { class: 'pd-num num', text: p.toFixed(2) }));
  }

  function renderSelection(set, items) {
    const sel = app.sel;
    const sig = JSON.stringify(['sel', sel.t0, sel.t1, set ? set.version : -1, items.map((i) => i.mark)]);
    put('win', sig, () => {
      const out = [sectionHeader('Selection', h('span', { class: 'sh-dot num', text: `${formatHMS(sel.t0)} – ${formatHMS(sel.t1)}` }))];
      for (const it of items) {
        const s = summarise(set, it.head, it.parsed, sel.t0, sel.t1, it.mark);
        out.push(h('div', { class: 'pd-head' }, h('span', { text: it.head.name })));
        if (!s.n) { out.push(h('p', { class: 'pd-line' }, 'Not read yet. ', textButton('Run on selection', () => run('selection')))); continue; }
        out.push(h('div', { class: 'pd-line num', text: it.head.kind === 'binary'
          ? `mean ${s.mean.toFixed(2)} \u00b7 ${s.above} of ${s.n} windows above ${it.mark}`
          : `${it.head.labels[s.top.cls]} in ${Math.round(100 * s.top.share)} % of ${s.n} windows` }));
      }
      return out;
    });
  }

  function renderAgree() {
    const set = currentSet();
    const items = shownItems();
    if (!items.length || !set || !set.size) { put('agree', `none|${!!set}`, () => []); return; }
    const scopeRec = P.scope === 'recording';
    const v = app.view.target;
    const [a, b] = scopeRec ? [0, app.rec.duration_s] : [v.t0, v.t0 + v.span];
    const sig = JSON.stringify([set.version, Math.round(a * 10), Math.round(b * 10), items.map((i) => [i.head.id, i.mark, !!i.track, !!i.parsed]), scopeRec]);
    put('agree', sig, () => {
      const out = [];
      const winItems = items.filter((i) => i.head.level !== 'recording');
      const recItems = items.filter((i) => i.head.level === 'recording');
      const withExpert = winItems.filter((i) => i.track);
      if (winItems.length) {
        out.push(sectionHeader('Against expert labels', h('span', { class: 'sh-dot', text: scopeRec ? 'recording' : 'this view' })));
        if (!withExpert.length) out.push(h('p', { class: 'pd-line', text: 'No expert labels in this recording to compare with.' }));
        for (const it of withExpert) {
          const g = agreement(set, it.head, it.parsed, it.track, a, b, it.mark);
          const dl = h('dl', { class: 'pd-agree' });
          dl.append(h('dt', { text: it.head.name }), h('dd', {}, `${g.agree} of ${g.compared} `, h('span', { text: 'windows agree' })));
          if (it.head.kind === 'binary') dl.append(h('dt', { text: 'Model only' }), h('dd', { class: 'num', text: String(g.modelOnly) }), h('dt', { text: 'Expert only' }), h('dd', { class: 'num', text: String(g.expertOnly) }));
          else dl.append(h('dt', { text: 'Differ' }), h('dd', { class: 'num', text: String(g.differ) }));
          out.push(dl);
        }
        if (withExpert.length) {
          const first = withExpert[0].head;
          if (first.kind === 'stages') {
            out.push(h('div', { class: 'pd-key' }, h('span', {}, h('i', { style: 'height:2px;background:var(--s-n2)' }), 'model'),
              h('span', {}, h('i', { style: 'height:1px;background:var(--c-muted)' }), 'expert'), h('span', {}, h('i', { class: 'k-differ' }), 'they differ')));
          } else {
            out.push(h('div', { class: 'pd-key', style: `--pd-c:var(${first.kind === 'binary' ? first.tokens[1] : first.tokens[0]})` },
              h('span', {}, h('i', { class: 'k-model' }), 'model'), h('span', {}, h('i', { class: 'k-expert' }), 'expert'), h('span', {}, h('i', { class: 'k-differ' }), 'they differ')));
          }
        }
      }
      if (recItems.length) {
        out.push(sectionHeader('Recording so far'));
        const dl = h('dl', { class: 'pd-agree' });
        for (const it of recItems) {
          const all = summarise(set, it.head, it.parsed, 0, app.rec.duration_s, it.mark);
          const view = summarise(set, it.head, it.parsed, v.t0, v.t0 + v.span, it.mark);
          if (!all.n) continue;
          if (it.head.kind === 'binary') {
            dl.append(h('dt', { text: it.head.name }), h('dd', {}, `${Math.round(100 * all.above / all.n)} % `, h('span', { text: 'of windows' })),
              h('dt', { text: '' }), h('dd', { class: 'num', text: `mean ${all.mean.toFixed(2)}${view.n ? ` · this view ${view.mean.toFixed(2)}` : ''}` }));
          } else {
            dl.append(h('dt', { text: it.head.name }), h('dd', {}, `${it.head.labels[all.top.cls]} `, h('span', { text: `${Math.round(100 * all.top.share)} % of windows` })));
          }
        }
        out.push(dl);
      }
      return out;
    });
  }

  // ------------------------------------------------------------------ the lab's token overlay (last section)
  function setTokens(node) {
    blocks.tokens.replaceChildren(...(node ? [sectionHeader('Tokens'), node] : []));
  }

  // ------------------------------------------------------------------ per frame (the panel follows the cursor and the view)
  let lastFollow = '', restSince = 0;
  let hadSel = false, scopeBeforeSel = null;
  function frame() {
    // A selection makes "Run on · Selection" available and chosen; clearing it gives the scope back.
    if (!!app.sel !== hadSel) {
      hadSel = !!app.sel;
      if (hadSel && P.scope !== 'selection') { scopeBeforeSel = P.scope; P.scope = 'selection'; }
      else if (!hadSel && P.scope === 'selection') { P.scope = scopeBeforeSel || 'view'; }
    }
    if (!isVisible()) { followTick(); return; }
    if (app.rec && !app.compact) { renderWindow(); renderRun(); renderAgree(); renderLines(); }
    followTick();
  }
  function followTick() {
    if (!P.follow || !isReady() || !app.rec || app.view.moving || engine.jobBusy) { restSince = 0; return; }
    const v = app.view.target;
    const key = `${recKey()}|${v.t0.toFixed(2)}|${v.span.toFixed(2)}|${P.heads.join(',')}`;
    if (key === lastFollow) return;
    const now = performance.now();
    if (!restSince) { restSince = now; setTimeout(() => app.invalidate(), 420); return; }
    if (now - restSince < 400) { setTimeout(() => app.invalidate(), 420 - (now - restSince)); return; }
    lastFollow = key; restSince = 0;
    if (planFor('view').reduce((a, p) => a + p.starts.length, 0) * speedS() < 10) run('view');
  }

  // ------------------------------------------------------------------ the canvas side (app.pred)
  const tokCache = new Map();
  let tokTheme = '';
  function tok(name) {
    const th = document.documentElement.getAttribute('data-theme') + '|' + (app.pal && app.pal.bg);
    if (th !== tokTheme) { tokCache.clear(); tokTheme = th; }
    if (!tokCache.has(name)) tokCache.set(name, getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888');
    return tokCache.get(name);
  }
  const makeCanvas = (w, hh) => { const c = document.createElement('canvas'); c.width = w; c.height = hh; return c; };

  function scene(now) {
    if (!lanesOn()) return null;
    let set = currentSet();
    let alpha = 1, stale = false;
    if ((!set || !set.size) && staleSet()) { set = staleSet(); alpha = 0.45; stale = true; }
    const items = shownItems().map((it) => ({ ...it, id: 'pred:' + it.head.id }));
    if (stale) {
      const map = P.parsed.get(set.encoder);
      for (const it of items) it.parsed = map ? map.get(it.head.id) : null;
    }
    const byId = new Map(items.map((i) => [i.id, i]));
    const shownEnc = encoderById(set ? set.encoder : P.encoder) || enc();
    const prec = (set ? set.precision : P.precision) === 'f16' ? 'float16' : 'int8';
    const job = engine.runs.job;
    const header = {
      left: `${shownEnc.name} encoder · ${prec} · ${stale ? 'read with the previous choice' : 'research model'}`,
      right: job && engine.jobBusy ? `${job.done} / ${job.n}` : '',
      error: !!(P.error && P.error.where === 'run'),
    };
    const parsedMap = P.parsed.get((set && set.encoder) || P.encoder);
    const gate = (item, w) => {
      const parent = item.head.parent ? headById(item.head.parent) : null;
      const pp = parent && parsedMap ? parsedMap.get(parent.id) : null;
      if (!pp || !set) return true;
      const pr = set.probs(w, parent.id, pp);
      if (!pr) return true;
      if (parent.kind === 'binary') return pr[1] >= 0.5;
      const top = argmax(pr);
      const want = item.head.id === 'hms_lat_pd' ? ['lpd', 'gpd'] : ['lrda', 'grda'];
      return want.includes(parent.classes[top]);
    };
    return {
      set, alpha, items, byId, now, tok, header, makeCanvas, gate,
      hoverT: hoverTime(), nameOf: (id) => (byId.get(id) ? byId.get(id).head.name : ''),
    };
  }
  function hoverTime() {
    if (P.pin) return P.pin.t;
    const c = app.cursor;
    if (c && c.kind && app.cursorTime) return app.cursorTime();
    return null;
  }

  /** Lane targets for main.js: [[id, height]]. */
  function laneTargets() {
    if (!lanesOn()) return [];
    const out = [['pred', LANE_H.header]];
    for (const hd of shownHeads()) out.push(['pred:' + hd.id, LANE_H[hd.kind]]);
    return out;
  }
  function stripTargets() {
    if (!lanesOn()) return [];
    return shownHeads().filter((hd) => !P.stripOff.includes(hd.id)).map((hd) => ['pred:' + hd.id, STRIP_H[hd.kind]]);
  }
  const laneNames = () => (lanesOn() ? ['Model', ...shownHeads().map((x) => x.name)] : []);

  /** The cursor chip's prediction part: "window 01:50–02:00 · seizure 0.96 · expert seizure". */
  function cursorPart(t) {
    if (!lanesOn()) return [];
    const set = currentSet();
    const items = shownItems();
    const parts = [];
    let expert = null, win = null;
    for (const it of items) {
      const r = predictReadout(set, it.head, it.parsed, t, it.mark);
      if (!r) continue;
      if (!win) { win = r; parts.push(`window ${windowRange(r.win.t0, r.win.t0 + r.window_s)}`); }
      parts.push(r.text);
      if (!expert && it.track) {
        const ex = expertLabel(it.head, it.track, r.win.t0, r.win.t0 + r.window_s);
        if (ex) expert = ex.votes ? `expert ${ex.text}` : `expert ${ex.text}`;
      }
    }
    if (expert) parts.push(expert);
    return parts;
  }
  /** Expert tracks the chip's model part already names at t ("expert seizure"). */
  function comparedTracks(t) {
    const out = new Set();
    if (!lanesOn()) return out;
    const set = currentSet();
    for (const it of shownItems()) if (it.track && predictReadout(set, it.head, it.parsed, t, it.mark)) out.add(it.track);
    return out;
  }
  /** The window under t (for the band through the traces): {t0, t1} or null. */
  function hoverWindow() {
    if (!lanesOn()) return null;
    const t = hoverTime();
    if (t == null) return null;
    const set = currentSet();
    for (const it of shownItems()) {
      const r = predictReadout(set, it.head, it.parsed, t, it.mark);
      if (r) return { t0: r.win.t0, t1: r.win.t0 + r.window_s };
    }
    return null;
  }
  function stripChip(t) {
    const set = currentSet();
    const parts = [];
    for (const it of shownItems()) {
      const r = predictReadout(set, it.head, it.parsed, t, it.mark);
      if (r) parts.push(it.head.kind === 'binary' ? `${it.head.name} ${r.p.toFixed(2)}` : `${it.head.name} ${r.text}`);
    }
    if (parts.length) parts.push(enc().name);
    return parts;
  }
  function laneTip(id) {
    const hd = headById(String(id).slice(5));
    if (!hd) return '';
    return `${hd.name}: a head trained on ${hd.trainedOn}, reading the ${enc().name} encoder. Research model.`;
  }
  /** A click in a model lane: frame and pin a read window; an unread stretch runs the view. */
  function clickLane(hit) {
    if (!hit) return;
    if (!hit.win) { run('view'); return; }
    const p = currentSet().passes.get(passKey(hit.item.head));
    const c = hit.win.t0 + p.window_s / 2;
    P.pin = { t: c };
    const v = app.view.target;
    app.view.set(c - v.span / 2, v.span, 'tween', { ms: 420 });
    app.invalidate(); soon();
  }
  function unpin() { if (!P.pin) return false; P.pin = null; app.invalidate(); soon(); return true; }
  function step(dir) {
    const set = currentSet();
    const items = shownItems();
    const v = app.view.tween ? app.view.tween.to : app.view.target;
    const t = P.pin ? P.pin.t : v.t0 + v.span / 2;
    const hit = stepMarked(set, items, t, dir);
    if (!hit) { app.flashChip && app.flashChip('No more marked windows in what has been read'); return; }
    const span = v.span;
    const m = (hit.t0 + hit.t1) / 2;
    app.view.set(Math.max(0, m - span / 2), span, 'tween', { ms: 420 });
    P.pin = { t: m };
    app.invalidate(); soon();
  }
  function onRecording() {
    P.pin = null; P.lastRun = null; P.lastJob = null; P.stale = null; P.error = P.error && P.error.where === 'run' ? null : P.error;
    engine.clear();
    memo.clear();
    soon();
  }
  function onDisplayChange() {
    if (!lanesOn() || P.displayNoteSeen) return;
    P.displayNoteSeen = true; P.displayNote = performance.now(); save();
    soon(); setTimeout(soon, 6100);
  }
  /** Hash: what the page shows goes into the link; a link that names predictions wins over storage. */
  function toHash(st) {
    if (app.compact) return;   // a phone shows no lanes: a link opened there keeps what it names
    const on = lanesOn();
    st.pe = on ? P.encoder : ''; st.pp = P.precision;
    st.ph = on ? shownHeads().map((x) => x.id) : [];
    st.pm = on ? Object.fromEntries(Object.entries(P.marks).filter(([id]) => st.ph.includes(id))) : {};
    st.ps = on ? P.stripOff.slice() : [];
  }
  function fromHash(st) {
    if (!st.predictSet) return;
    if (st.pe) { P.encoder = st.pe; P.precision = st.pp; }
    if (st.ph && st.ph.length) { P.heads = st.ph.slice(); P.fromLink = true; }
    P.marks = { ...P.marks, ...(st.pm || {}) };
    P.stripOff = (st.ps || []).slice();
    save();
  }
  function setStrip(id, on) {
    P.stripOff = on ? P.stripOff.filter((x) => x !== id) : [...new Set([...P.stripOff, id])];
    app.saveHash(); app.invalidate();
  }
  function stripMenuRows() {
    if (!lanesOn()) return [];
    return shownHeads().map((hd) => ({ id: hd.id, name: hd.name, on: !P.stripOff.includes(hd.id) }));
  }
  /** After a link: once the model is here and the recording open, read the view so the link shows the same. */
  async function afterOpen() {
    await probe();
    if (P.fromLink && shownHeads().length) {
      const c = P.cached[curKey()] || {};
      if (c.done) { await ensureLoaded(); run('view'); }
    } else await ensureLoaded();
    soon();
  }

  fromHash(app.st);
  if (!(self.crossOriginIsolated === true)) P.caps = null;
  probe().then(() => ensureLoaded());

  app.pred = {
    P, engine, scene, laneTargets, stripTargets, laneNames, cursorPart, hoverWindow, stripChip, laneTip, clickLane,
    unpin, step, comparedTracks, run: (s) => run(s || 'view'), onRecording, onDisplayChange, toHash, fromHash, setStrip, stripMenuRows,
    afterOpen, lanesOn, isMarked,
  };

  function onShow() { memo.clear(); refresh(); }
  refresh();
  return { el, frame, refresh, onShow, setTokens };
}

