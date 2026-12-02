// The Measures tab: a head diagram (the montage, or a scalp map of one measure) and a readable summary of
// quantitative EEG for the page on screen or a selected stretch, from /api/measures (see API.md).
// The formatting and table logic at the top is pure (tested in node); buildMeasures() makes the panel section.

import { h, textButton, sectionHeader } from './ui.js';
import { formatHMS, clamp, easeOutCubic } from './util.js';
import { channelSide } from './channels.js';
import { font, tabText, tabWidth } from './plot.js';
import { snapper } from './layout.js';
import { HeadCanvas, buildMap, channelElectrodes, electrode, twoDigits, viridisCss } from './headmap.js';

/** Views longer than this are not measured automatically (10 min). */
export const AUTO_MAX_S = 600;
/** A selection shorter than this is ignored: the page is measured instead. */
export const MIN_SEL_S = 1;
/** While the view moves the measures follow it: one request at a time, started at most this often. */
const FOLLOW_GAP_MS = 33;
/** A request slower than this dims the old values until the new ones arrive (a quick one never flickers). */
const SLOW_MS = 350;

const DASH = '–';
const MINUS = '−';
const NNBSP = ' ';

/** What the head can show. band: index into the five bands; key: the electrode field of a ratio. */
export const MODES = [
  { id: 'montage', label: 'Montage', sub: 'electrodes and derivations' },
  { id: 'delta', label: 'Delta', band: 0, sub: '1–4 Hz' },
  { id: 'theta', label: 'Theta', band: 1, sub: '4–8 Hz' },
  { id: 'alpha', label: 'Alpha', band: 2, sub: '8–13 Hz' },
  { id: 'beta', label: 'Beta', band: 3, sub: '13–30 Hz' },
  { id: 'gamma', label: 'Gamma', band: 4, sub: '30–45 Hz' },
  { id: 'adr', label: 'Alpha/delta', key: 'adr', sub: 'α / δ' },
  { id: 'theta_beta', label: 'Theta/beta', key: 'theta_beta', sub: 'θ / β' },
  { id: 'slow_fast', label: 'Slow/fast', key: 'slow_fast', sub: '(δ + θ) / (α + β)' },
];
const modeOf = (id) => MODES.find((m) => m.id === id) || MODES[0];

/** An electrode's value for a map mode: a band's share of 1–45 Hz power in percent, or a ratio. Null if absent. */
export function modeValue(mode, el) {
  if (!el) return null;
  let v = null;
  if (mode.band != null) v = el.rel && el.rel[mode.band] != null ? 100 * el.rel[mode.band] : null;
  else if (mode.key) v = el[mode.key];
  return v != null && Number.isFinite(v) ? v : null;
}

/** A map value as shown: "42%" for a share, "1.3" (two significant digits) for a ratio. */
export function formatModeValue(mode, v) {
  if (v == null || !Number.isFinite(v)) return DASH;
  return mode.band != null ? `${twoDigits(v)}%` : twoDigits(v);
}

/** What a map's colours measure, under the colour bar. */
export function modeUnits(mode) {
  if (mode.band != null) return `${mode.label} ${mode.sub}, share of 1–45 Hz power`;
  return `${mode.label} power ratio, log scale`;
}

/** A ratio to two decimals, or to two significant figures when it is under 0.1 (0.031, not 0.03). */
export function fmtRatio(x, dec = 2) {
  if (x == null || !Number.isFinite(x)) return DASH;
  const a = Math.abs(x);
  const d = a > 0 && a < 0.0995 ? Math.min(5, dec - 1 - Math.floor(Math.log10(a))) : dec;
  return x.toFixed(d).replace('-', MINUS);
}
/** A signed index: "+0.12", "−0.12", "0.00". */
export function fmtSigned(x, dec = 2) {
  if (x == null || !Number.isFinite(x)) return DASH;
  const s = Math.abs(x).toFixed(dec);
  if (+s === 0) return (0).toFixed(dec);
  return (x < 0 ? MINUS : '+') + s;
}
export const fmtHz = (x) => (x == null || !Number.isFinite(x) ? DASH : `${x.toFixed(1)} Hz`);
export const fmtPct = (f) => (f == null || !Number.isFinite(f) ? DASH : `${Math.round(100 * f)}${NNBSP}%`);

/** "Page 00:01:20 – 00:01:30 · 9 windows" (+ " · sampled"). */
export function scopeLine({ kind = 'page', t0, t1, segments, sampled = false }) {
  if (!Number.isFinite(t0) || !Number.isFinite(t1)) return '';
  const dec = t1 - t0 < 10 && (t0 % 1 || t1 % 1) ? 1 : 0;
  const parts = [`${kind === 'selection' ? 'Selection' : 'Page'} ${formatHMS(t0, dec)} – ${formatHMS(t1, dec)}`];
  if (segments != null) parts.push(`${segments} window${segments === 1 ? '' : 's'}`);
  if (sampled) parts.push('sampled');
  return parts.join(' · ');
}

/**
 * The asymmetry bar: the index (L − R) / (L + R) of alpha/delta. Negative means a lower ratio, more slowing, on the
 * left, so the bar extends to the left in the left colour; positive to the right. frac is the share of the half
 * width, full at |ai| >= full.
 */
export function asymBar(ai, full = 0.5) {
  if (ai == null || !Number.isFinite(ai) || ai === 0) return { side: '', frac: 0 };
  return { side: ai < 0 ? 'L' : 'R', frac: clamp(Math.abs(ai) / full, 0, 1) };
}

const ai = (l, r) => (l != null && r != null && Number.isFinite(l) && Number.isFinite(r) && l + r !== 0 ? (l - r) / (l + r) : null);

/**
 * Rows of the sides table: [{label, title, l, r, ai}] — by "territories" (ACA, MCA, PCA) or "regions" (frontal …
 * occipital), then the hemispheres. l and r are alpha/delta ratios.
 */
export function sideRows(d, by = 'territories') {
  if (!d || !d.available) return [];
  const rows = [];
  const groups = by === 'regions' ? d.regions || [] : d.territories || [];
  const labels = [];
  for (const g of groups) if ((g.side === 'L' || g.side === 'R') && !labels.includes(g.label)) labels.push(g.label);
  const terrAi = new Map(((d.asymmetry && d.asymmetry.territories) || []).map((t) => [t.id, t.ai_adr]));
  for (const label of labels) {
    const L = groups.find((g) => g.label === label && g.side === 'L');
    const R = groups.find((g) => g.label === label && g.side === 'R');
    const l = L ? L.adr : null, r = R ? R.adr : null;
    const idx = by === 'territories' && terrAi.has(label) ? terrAi.get(label) : ai(l, r);
    const names = (g) => (g ? g.electrodes.map((n) => (electrode(n) || { name: n }).name).join(' ') : '');
    rows.push({ label, title: `Left: ${names(L)} · Right: ${names(R)}`, l, r, ai: idx ?? null });
  }
  const hl = d.hemispheres && d.hemispheres.L ? d.hemispheres.L.adr : null;
  const hr = d.hemispheres && d.hemispheres.R ? d.hemispheres.R.adr : null;
  const hai = d.asymmetry && d.asymmetry.hemisphere_ai_adr != null ? d.asymmetry.hemisphere_ai_adr : ai(hl, hr);
  rows.push({ label: 'Hemisphere', title: 'Left: Fp1 F7 F3 T3 C3 T5 P3 O1 · Right: Fp2 F8 F4 T4 C4 T6 P4 O2', l: hl, r: hr, ai: hai });
  return rows;
}

/** The facts list: [[label, value, title]]. */
export function facts(d) {
  if (!d || !d.available) return [];
  const g = d.global || {};
  const peak = d.peak || {};
  const sef = d.sef95 || {};
  const clean = (d.electrodes || []).map((e) => e.clean).filter((x) => x != null && Number.isFinite(x));
  const meanClean = clean.length ? clean.reduce((a, b) => a + b, 0) / clean.length : null;
  const bsi = d.asymmetry && d.asymmetry.pdbsi ? d.asymmetry.pdbsi.all : null;
  const sefText = sef.left == null && sef.right == null ? DASH
    : `${sef.left == null ? DASH : sef.left.toFixed(1)} / ${sef.right == null ? DASH : sef.right.toFixed(1)} Hz`;
  const ng = d.global_electrodes;
  const few = ng != null && ng < 19;
  return [
    [few ? `Alpha/delta, whole head (${ng} electrodes)` : 'Alpha/delta, whole head', fmtRatio(g.adr),
      `Alpha (8–13 Hz) over delta (1–4 Hz) power, ${few ? `the ${ng} 10-20 electrodes this recording has` : 'all 19 10-20 electrodes'}`],
    ['Theta/beta', fmtRatio(g.theta_beta), 'Theta (4–8 Hz) over beta (13–30 Hz) power'],
    ['Slow/fast', fmtRatio(g.slow_fast), '(Delta + theta) over (alpha + beta) power'],
    ['Symmetry index', fmtRatio(bsi), 'Pairwise brain symmetry index (pdBSI), 1–25 Hz: 0 symmetric, 1 maximally different'],
    ['Posterior rhythm', peak.posterior_hz == null ? 'no clear peak' : fmtHz(peak.posterior_hz), 'Dominant 4–13 Hz peak over O1 and O2'],
    ['Spectral edge 95 %', sefText, 'Left / right: the frequency below which 95 % of 1–30 Hz power lies'],
    ['Clean signal', fmtPct(meanClean), 'Share of 2 s windows used, mean over the electrodes'],
  ];
}

/** The span to measure: a selection of at least 1 s, else the page [t0, t0 + span). */
export function wantedScope(view, sel) {
  if (sel && Number.isFinite(sel.t0) && Number.isFinite(sel.t1) && Math.abs(sel.t1 - sel.t0) >= MIN_SEL_S) {
    return { kind: 'selection', t0: Math.min(sel.t0, sel.t1), t1: Math.max(sel.t0, sel.t1) };
  }
  return { kind: 'page', t0: view.t0, t1: view.t0 + view.span };
}

const NOTES = [
  'Alpha/delta compares the power of alpha waves (8–13 Hz) with that of delta waves (1–4 Hz). Lower values mean slower activity.',
  'Asymmetry compares the two sides: (left − right) / (left + right) of alpha/delta. Below zero the left side is slower, above zero the right side is; the bar points to the slower side.',
  'Territories group electrodes by the areas the anterior, middle and posterior cerebral arteries supply (ACA, MCA, PCA). Scalp electrodes only approximate them.',
  'The symmetry index is 0 when the spectra of the two sides match and rises towards 1 as they differ. The spectral edge is the frequency below which 95 % of the 1–30 Hz power lies.',
  'Everything here is computed on the unfiltered signal, with each electrode against the average of all scalp electrodes, whatever montage is displayed.',
  'These numbers are a viewing aid, not a diagnosis.',
];

// ---------------------------------------------------------------------------
// The panel section

export function buildMeasures(app, { isVisible }) {
  let mode = 'montage';
  try { mode = modeOf(localStorage.getItem('eegview-measure') || 'montage').id; } catch { /* ignore */ }
  let by = 'territories';
  try { by = localStorage.getItem('eegview-measure-by') === 'regions' ? 'regions' : 'territories'; } catch { /* ignore */ }

  // --- head and its menu
  // What the head shows, as three short rows of options that are always in sight (the choice is underlined).
  const modeOpts = new Map();
  const modeRow = (label, tip, modes) => [
    h('span', { class: 'or-label', text: label, title: tip }),
    h('div', { class: 'or-opts' }, ...modes.map((m) => {
      const b = h('button', {
        type: 'button', class: 'or-opt', role: 'radio', text: m.label,
        title: m.id === 'montage' ? 'The electrodes and the derivations of the montage on screen' : `${m.label}: ${m.sub}`,
        onclick: () => setMode(m.id),
      });
      modeOpts.set(m.id, b);
      return b;
    })),
  ];
  const modeBar = h('div', { class: 'ms-modes', role: 'radiogroup', 'aria-label': 'What the head shows' },
    ...modeRow('Head', 'The head as a diagram of the montage', [MODES[0]]),
    ...modeRow('Band', 'Colour the head by one frequency band: its share of 1–45 Hz power at each electrode', MODES.filter((m) => m.band != null)),
    ...modeRow('Ratio', 'Colour the head by a ratio of band powers at each electrode', MODES.filter((m) => m.key)));
  const headCanvas = h('canvas', { class: 'ms-head', 'aria-label': 'Head diagram' });
  const headWrap = h('div', { class: 'ms-head-wrap' }, headCanvas);
  const head = new HeadCanvas(headCanvas, { onHover: (e) => headHover(e) });
  const legLo = h('span', { class: 'ms-leg-lo num' });
  const legHi = h('span', { class: 'ms-leg-hi num' });
  const legBar = h('span', { class: 'ms-leg-bar', style: `background: linear-gradient(90deg, ${viridisCss()})` });
  const legUnits = h('div', { class: 'ms-leg-units' });
  const legMap = h('div', { class: 'ms-leg-map' }, h('div', { class: 'ms-leg-row' }, legLo, legBar, legHi), legUnits);
  const legMontage = h('div', { class: 'ms-leg-montage' });
  const legend = h('div', { class: 'ms-legend' }, legMap, legMontage);

  // --- scope and status
  const scope = h('div', { class: 'caption num ms-scope' });
  const status = h('div', { class: 'ms-status' });

  // --- sides table
  const tTerr = textButton('Territories', () => setBy('territories'));
  const tReg = textButton('Regions', () => setBy('regions'));
  const sidesHead = sectionHeader('Alpha/delta', h('span', { class: 'ms-toggle' }, tTerr, h('span', { class: 'sh-dot', text: '·' }), tReg));
  const sides = h('div', { class: 'ms-sides', role: 'table', 'aria-label': 'Alpha/delta ratio by side' });

  // --- facts and spectrum
  const factList = h('dl', { class: 'ms-facts' });
  const specCanvas = h('canvas', { class: 'ms-spec', 'aria-label': 'Mean power spectrum, left and right' });
  const specHead = sectionHeader('Spectrum', h('span', { class: 'ckey-row ms-spec-key' },
    h('span', { class: 'ckey-item' }, h('span', { class: 'ckey-dot', style: 'background: var(--c-left)' }), h('span', { text: 'Left' })),
    h('span', { class: 'ckey-item' }, h('span', { class: 'ckey-dot', style: 'background: var(--c-right)' }), h('span', { text: 'Right' }))));

  // --- notes
  const notes = h('div', { class: 'ms-notes' }, h('div', { class: 'ms-notes-in' }, ...NOTES.map((t) => h('p', { text: t }))));
  let notesOpen = false;
  const notesBtn = textButton('What these mean', () => {
    notesOpen = !notesOpen;
    notes.classList.toggle('open', notesOpen);
    notesBtn.setAttribute('aria-expanded', String(notesOpen));
  }, 'ms-notes-btn');
  notesBtn.setAttribute('aria-expanded', 'false');

  const dataBlock = h('div', { class: 'ms-data' },
    sidesHead, sides,
    sectionHeader('Summary'), factList,
    specHead, h('div', { class: 'ms-spec-wrap' }, specCanvas));
  const empty = h('div', { class: 'list-empty' });
  const body = h('div', { class: 'pad ms-pad' },
    modeBar, headWrap, legend, scope, status, dataBlock, h('div', { class: 'ms-foot' }, notesBtn, notes));
  const el = h('section', { class: 'sec sec-measures' }, empty, body);

  // --- state
  let recKey = '';
  let data = null, dataScope = null, dataSeq = 0;
  let loading = false, error = null, tooLong = false;
  let wantKey = '', fetchedKey = '', forcedKey = '';
  let timer = 0, ctl = null, want = null, lastStart = 0, slow = false, slowTimer = 0;
  let mapCache = { key: '', map: null };
  const interpCache = { key: '', it: null };
  let sceneSig = '';
  let themeRev = 0;

  function setMode(id) {
    mode = modeOf(id).id;
    try { localStorage.setItem('eegview-measure', mode); } catch { /* ignore */ }
    renderAll();
  }
  function setBy(v) {
    by = v;
    try { localStorage.setItem('eegview-measure-by', v); } catch { /* ignore */ }
    renderSides();
  }

  // --- what the view asks for, and fetching

  function currentMontage() {
    const rec = app.rec;
    if (!rec) return null;
    return rec.montages.find((m) => m.id === app.montageId) || (app.shown && app.shown.montage) || null;
  }
  /** The montage the traces show now (hover rows index it; it trails a montage change by a few frames). */
  function shownMontage() { return (app.shown && app.shown.montage) || currentMontage(); }

  /** Called every rendered frame (and when the tab is shown or a selection changes). Cheap when nothing changed. */
  function frame() {
    if (!isVisible()) return;
    const rec = app.rec, ds = app.ds;
    const rk = rec && ds ? `${ds.id}|${rec.id}` : '';
    if (rk !== recKey) {
      recKey = rk;
      if (ctl) ctl.abort();
      clearTimeout(timer); clearTimeout(slowTimer);
      ctl = null; timer = 0; want = null; slow = false;
      data = null; dataScope = null; error = null; loading = false; tooLong = false;
      wantKey = ''; fetchedKey = ''; forcedKey = '';
      renderAll();
    }
    updateScene();
    if (!rec) return;
    if (rec.measures && rec.measures.available === false) return;
    // The page as displayed, so the numbers and the map follow the traces while they move.
    const sc = wantedScope(app.view.disp || app.view.target, app.sel);
    const key = `${rk}|${sc.kind}|${sc.t0.toFixed(2)}|${sc.t1.toFixed(2)}`;
    if (key === wantKey) return;
    wantKey = key;
    if (sc.kind === 'page' && sc.t1 - sc.t0 > AUTO_MAX_S && key !== forcedKey) {
      want = null; clearTimeout(timer); timer = 0;
      if (!tooLong) { tooLong = true; renderStatus(); }
      return;
    }
    if (tooLong) { tooLong = false; renderStatus(); }
    // A request for the other kind of span (page / selection) is no longer wanted; one for an earlier page is
    // let finish, so that a slow link still shows something while the view keeps moving.
    if (ctl && want && want.sc.kind !== sc.kind) { ctl.abort(); ctl = null; loading = false; }
    want = { key, sc };
    pump();
  }

  /** Start the wanted request when none is in flight, no sooner than FOLLOW_GAP_MS after the last one started. */
  function pump() {
    if (ctl || timer || !want) return;
    if (want.key === fetchedKey && !error) { want = null; return; }
    const wait = lastStart + FOLLOW_GAP_MS - performance.now();
    if (wait > 0) { timer = setTimeout(() => { timer = 0; pump(); }, wait); return; }
    const w = want;
    want = null;
    load(w.key, w.sc);
  }

  async function load(key, sc) {
    if (!app.rec || !app.ds) return;
    if (ctl) ctl.abort();
    const c = ctl = new AbortController();
    const first = !data;
    loading = true; error = null; fetchedKey = key; lastStart = performance.now();
    clearTimeout(slowTimer);
    slowTimer = setTimeout(() => { if (c === ctl) { slow = true; renderStatus(); } }, SLOW_MS);
    if (first) renderStatus();
    let r;
    try {
      r = await app.api.measures(app.ds.id, app.rec.id, sc.t0, sc.t1, c.signal);
    } catch (e) {
      if (c !== ctl) return;
      ctl = null; loading = false; slow = false; clearTimeout(slowTimer);
      if (e.name === 'AbortError') { pump(); return; }
      error = e; fetchedKey = '';
      renderStatus();
      return;
    }
    if (c !== ctl) return;
    ctl = null;
    loading = false; slow = false; clearTimeout(slowTimer);
    data = r; dataScope = sc; dataSeq++;
    renderAll();
    pump();
  }
  function retry() {
    error = null; wantKey = ''; fetchedKey = '';
    frame();
  }
  function computeNow() {
    const sc = wantedScope(app.view.disp || app.view.target, app.sel);
    forcedKey = `${recKey}|${sc.kind}|${sc.t0.toFixed(2)}|${sc.t1.toFixed(2)}`;
    tooLong = false; wantKey = '';
    frame();
  }

  // --- the head

  function hoverRow() { return app.hover && app.hover.row >= 0 ? app.hover.row : -1; }
  /** Name of the hovered trace row, or ''. */
  function hoverName() {
    const m = shownMontage(), r = hoverRow();
    return m && r >= 0 && m.channels[r] ? m.channels[r].name : '';
  }

  function montageScene(m) {
    const hidden = new Set(app.st.hide || []);
    const electrodes = new Map(), lines = [];
    const chans = m ? m.channels : [];
    const hn = hoverName();
    const highlight = new Set();
    chans.forEach((c, i) => {
      if (c.kind && c.kind !== 'eeg' && c.kind !== 'eog') return;
      const es = channelElectrodes(c.name);
      const shown = !hidden.has(c.name);
      for (const e of es) {
        const cur = electrodes.get(e.key);
        if (!cur) electrodes.set(e.key, { ...e, used: shown });
        else if (shown) cur.used = true;
        if (hn && c.name === hn) highlight.add(e.key);
      }
      if (es.length === 2 && es[0].key !== es[1].key) {
        lines.push({ a: es[0].key, b: es[1].key, side: channelSide(c.name), hidden: !shown, hot: !!hn && c.name === hn });
      }
    });
    return { electrodes: [...electrodes.values()], lines, highlight, labels: true };
  }

  function mapFor(md) {
    const k = `${dataSeq}|${md.id}`;
    if (mapCache.key === k) return mapCache.map;
    const els = placedElectrodes(md);
    const map = buildMap(els, { log: !!md.key, cache: interpCache });
    mapCache = { key: k, map };
    return map;
  }
  function placedElectrodes(md) {
    const out = [];
    for (const e of (data && data.electrodes) || []) {
      const p = electrode(e.name);
      if (!p || !p.scalp) continue;
      const value = modeValue(md, e);
      out.push({ ...p, value, hollow: value == null || (md.key && !(value > 0)), used: true });
    }
    return out;
  }

  function updateScene() {
    const md = modeOf(mode);
    const m = currentMontage();
    const hidden = (app.st.hide || []).join(',');
    const hasData = !!(data && data.available);
    const sig = [mode, hasData ? dataSeq : -1, m ? m.id : '', recKey, hidden, hoverName(), themeRev].join('|');
    if (sig === sceneSig) return;
    sceneSig = sig;
    const pal = app.pal;
    let scene;
    if (md.id === 'montage' || !hasData) {
      scene = montageScene(m);
      scene.map = null;
    } else {
      const ms = montageScene(m);
      scene = { electrodes: placedElectrodes(md), lines: [], highlight: ms.highlight, labels: true, map: mapFor(md) };
    }
    scene.pal = pal;
    scene.format = (v) => formatModeValue(md, v);
    head.set(scene);
  }

  /** Hovering an electrode on the head lights up the trace rows that use it. */
  function headHover(e) {
    const m = shownMontage();
    let rows = null;
    if (e && m) {
      rows = new Set();
      m.channels.forEach((c, i) => { if (channelElectrodes(c.name).some((x) => x.key === e.key)) rows.add(i); });
      if (!rows.size) rows = null;
    }
    app.headRows = rows;
    app.invalidate();
  }

  // --- rendering the text parts

  function renderAll() {
    const rec = app.rec;
    empty.classList.toggle('on', !rec);
    empty.textContent = rec ? '' : (app.recLoading ? 'Loading…' : 'No recording open');
    body.classList.toggle('hidden', !rec);
    for (const [id, b] of modeOpts) { b.classList.toggle('sel', id === mode); b.setAttribute('aria-checked', String(id === mode)); }
    sceneSig = '';
    updateScene();
    renderLegend();
    renderStatus();
    renderSides();
    renderFacts();
    setSpectrum();
  }

  function renderLegend() {
    const md = modeOf(mode);
    const map = md.id !== 'montage' && data && data.available ? mapFor(md) : null;
    legMap.classList.toggle('on', !!map);
    legMontage.classList.toggle('on', !map);
    if (map) {
      legLo.textContent = formatModeValue(md, map.lo);
      legHi.textContent = formatModeValue(md, map.hi);
      legUnits.textContent = modeUnits(md);
    } else {
      const off = (app.rec && app.rec.measures && app.rec.measures.available === false) || (data && data.available === false);
      legMontage.textContent = md.id === 'montage' || off || tooLong ? montageCaption() : (error ? '' : 'The map appears once the measures are in.');
    }
  }
  function montageCaption() {
    const m = currentMontage();
    if (!m) return '';
    const eeg = m.channels.filter((c) => !c.kind || c.kind === 'eeg' || c.kind === 'eog');
    const bip = eeg.filter((c) => channelElectrodes(c.name).length === 2).length;
    const placed = new Set();
    for (const c of eeg) for (const e of channelElectrodes(c.name)) placed.add(e.key);
    if (bip && bip * 2 > eeg.length) return `${bip} bipolar derivations; lines join each pair`;
    if (!placed.size) return 'No electrode positions in this montage';
    return `${placed.size} electrodes placed${m.name ? ' · ' + m.name : ''}`;
  }

  function renderStatus() {
    const rec = app.rec;
    const av = rec && rec.measures;
    status.replaceChildren();
    let unavailable = av && av.available === false ? av.why : (data && data.available === false ? data.why : '');
    if (unavailable) {
      status.append(h('p', { text: unavailable || 'Measures are not available for this recording.' }));
    } else if (error) {
      status.append(h('p', { class: 'ms-err' }, h('span', { text: error.message || 'Could not compute the measures.' }), ' ', textButton('Retry', retry)));
    } else if (tooLong) {
      status.append(h('p', {}, h('span', { text: 'Zoom in, or select a stretch, to compute measures. ' }), textButton('Compute for this view', computeNow)));
    }
    status.classList.toggle('on', status.childNodes.length > 0);
    renderLegend();
    const has = data && data.available;
    scope.textContent = has ? scopeLine({ kind: dataScope ? dataScope.kind : 'page', t0: data.t0, t1: data.t1, segments: data.segments, sampled: data.sampled })
      : (loading ? 'Computing…' : '');
    dataBlock.classList.toggle('hidden', !!unavailable);
    const stale = (loading && slow) || tooLong || !!error;
    dataBlock.classList.toggle('dim', stale || !has);
    headWrap.classList.toggle('dim', (stale) && mode !== 'montage');
    scope.classList.toggle('dim', stale);
  }

  function renderSides() {
    tTerr.classList.toggle('sel', by === 'territories');
    tReg.classList.toggle('sel', by === 'regions');
    tTerr.setAttribute('aria-pressed', String(by === 'territories'));
    tReg.setAttribute('aria-pressed', String(by === 'regions'));
    let rows = sideRows(data, by);
    if (!rows.length) {
      // Placeholders with dashes, so the layout is there before the numbers.
      const labels = by === 'regions' ? ['Frontal', 'Central', 'Temporal', 'Parietal', 'Occipital'] : ['ACA', 'MCA', 'PCA'];
      rows = [...labels, 'Hemisphere'].map((label) => ({ label, title: '', l: null, r: null, ai: null }));
    }
    const headRow = h('div', { class: 'ms-row ms-row-head', role: 'row' },
      h('span', { role: 'columnheader' }), h('span', { class: 'ms-num', role: 'columnheader', text: 'Left' }),
      h('span', { class: 'ms-num', role: 'columnheader', text: 'Right' }), h('span', { class: 'ms-num ms-asym-h', role: 'columnheader', text: 'Asymmetry' }));
    const old = new Map([...sides.querySelectorAll('.ms-row[data-label]')].map((n) => [n.dataset.label, n]));
    const nodes = rows.map((r) => {
      const bar = asymBar(r.ai);
      const prev = old.get(r.label);
      const fill = prev ? prev.querySelector('.ms-bar-fill') : h('span', { class: 'ms-bar-fill' });
      fill.className = `ms-bar-fill ${bar.side === 'L' ? 'left' : bar.side === 'R' ? 'right' : ''}`;
      // Scale from the centre line: to the left for a slower left side, to the right for a slower right side.
      fill.style.transform = `scaleX(${bar.side === 'L' ? -bar.frac : bar.frac})`;
      const row = h('div', { class: `ms-row${r.label === 'Hemisphere' ? ' ms-row-hemi' : ''}`, role: 'row', dataset: { label: r.label } },
        h('span', { class: 'ms-label', role: 'rowheader', text: r.label, title: r.title || null }),
        h('span', { class: 'ms-num', role: 'cell', text: fmtRatio(r.l) }),
        h('span', { class: 'ms-num', role: 'cell', text: fmtRatio(r.r) }),
        h('span', { class: 'ms-asym', role: 'cell' },
          h('span', { class: 'ms-bar', title: r.ai == null ? '' : (r.ai < 0 ? 'Lower alpha/delta on the left' : r.ai > 0 ? 'Lower alpha/delta on the right' : 'Symmetric') }, h('span', { class: 'ms-bar-zero' }), fill),
          h('span', { class: 'ms-num', text: fmtSigned(r.ai) })));
      return row;
    });
    sides.replaceChildren(headRow, ...nodes);
  }

  function renderFacts() {
    let list = facts(data);
    if (!list.length) list = facts({ available: true }).map(([k, , t]) => [k, DASH, t]);
    factList.replaceChildren(...list.flatMap(([k, v, t]) => [h('dt', { text: k, title: t }), h('dd', { class: 'num', text: v })]));
  }

  // --- spectrum (eased between replies)

  let spec = null;             // {freqs, left, right, peak}
  let specFrom = null, specStart = 0, specRaf = 0;
  function setSpectrum() {
    const d = data && data.available ? data : null;
    const next = d && d.spectrum && d.spectrum.freqs ? { freqs: d.spectrum.freqs, left: d.spectrum.left, right: d.spectrum.right, peak: d.peak ? d.peak.posterior_hz : null } : null;
    specFrom = spec && next && spec.freqs.length === next.freqs.length ? spec : null;
    spec = next;
    specStart = performance.now();
    drawSpecSoon();
  }
  function drawSpecSoon() { if (!specRaf) specRaf = requestAnimationFrame((t) => { specRaf = 0; if (drawSpectrum(t)) drawSpecSoon(); }); }

  function drawSpectrum(now) {
    const cssW = specCanvas.clientWidth, cssH = specCanvas.clientHeight;
    if (!cssW || !cssH || !app.pal) return false;
    const dpr = window.devicePixelRatio || 1;
    const W = Math.round(cssW * dpr), H = Math.round(cssH * dpr);
    if (specCanvas.width !== W || specCanvas.height !== H) { specCanvas.width = W; specCanvas.height = H; }
    const ctx = specCanvas.getContext('2d');
    const pal = app.pal, s = snapper(dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    const f = specFrom ? easeOutCubic(clamp((now - specStart) / 240, 0, 1)) : 1;
    const box = { x0: 30, x1: cssW - 2, y0: 16, y1: cssH - 18 };
    const F0 = 1, F1 = 45;
    const X = (hz) => box.x0 + ((hz - F0) / (F1 - F0)) * (box.x1 - box.x0);
    ctx.font = font(10.5, 400);
    ctx.textBaseline = 'middle';
    // Band boundaries and letters.
    const bands = [[1, 4, 'δ'], [4, 8, 'θ'], [8, 13, 'α'], [13, 30, 'β'], [30, 45, 'γ']];
    ctx.fillStyle = pal.grid;
    for (const [lo] of bands.slice(1)) ctx.fillRect(s.line(X(lo)) - s.px / 2, box.y0, s.px, box.y1 - box.y0);
    ctx.fillStyle = pal.muted;
    ctx.textAlign = 'center';
    for (const [lo, hi, sym] of bands) ctx.fillText(sym, Math.round(X((lo + hi) / 2)), 7);
    // Frequency labels at the band edges.
    ctx.fillStyle = pal.faint;
    // Band edges as frequency labels, skipping any that would crowd its neighbour on a narrow panel.
    let lastX = -Infinity;
    for (const hz of [1, 4, 8, 13, 30, 45]) {
      const x = X(hz);
      if (hz !== 45 && x - lastX < 18) continue;
      if (hz === 45 && x - lastX < 22) continue;
      const al = hz === 1 ? 'left' : hz === 45 ? 'right' : 'center';
      tabText(ctx, String(hz), Math.round(x), cssH - 7, al);
      lastX = x;
    }
    ctx.textAlign = 'left';
    // Axis hairline along the bottom.
    ctx.fillStyle = pal.line;
    ctx.fillRect(box.x0, s.edge(box.y1), box.x1 - box.x0, s.px);
    if (!spec) return false;
    const mix = (a, b) => (a == null ? b : b == null ? a : a + (b - a) * f);
    const curves = [];
    for (const [k, col] of [['left', pal.left], ['right', pal.right]]) {
      const to = spec[k];
      if (!to) continue;
      const from = specFrom && specFrom[k];
      curves.push({ col, vals: to.map((v, i) => { const a = from ? from[i] : null; return mix(a != null && a > 0 ? Math.log10(a) : null, v != null && v > 0 ? Math.log10(v) : null); }) });
    }
    let lo = Infinity, hi = -Infinity;
    for (const c of curves) spec.freqs.forEach((hz, i) => { const v = c.vals[i]; if (hz >= F0 && hz <= F1 && v != null) { lo = Math.min(lo, v); hi = Math.max(hi, v); } });
    if (!(hi > lo)) { lo -= 0.5; hi += 0.5; }
    const pad = (hi - lo) * 0.06;
    lo -= pad; hi += pad;
    const Y = (v) => box.y1 - ((v - lo) / (hi - lo)) * (box.y1 - box.y0);
    // Decade lines with their values, µV²/Hz.
    ctx.font = font(10, 400);
    for (let d = Math.ceil(lo); d <= Math.floor(hi); d++) {
      const y = s.line(Y(d));
      ctx.fillStyle = pal.grid;
      ctx.fillRect(box.x0, y - s.px / 2, box.x1 - box.x0, s.px);
      ctx.fillStyle = pal.faint;
      tabText(ctx, decade(d), box.x0 - 5, Math.round(y), 'right');
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(box.x0, box.y0 - 2, box.x1 - box.x0, box.y1 - box.y0 + 2); ctx.clip();
    ctx.lineWidth = 1.25; ctx.lineJoin = 'round';
    for (const c of curves) {
      ctx.strokeStyle = c.col;
      ctx.beginPath();
      let pen = false;
      spec.freqs.forEach((hz, i) => {
        const v = c.vals[i];
        if (v == null || hz < F0 || hz > F1) { pen = false; return; }
        const x = X(hz), y = Y(v);
        if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; }
      });
      ctx.stroke();
    }
    ctx.restore();
    // The posterior peak.
    if (spec.peak != null && spec.peak >= F0 && spec.peak <= F1) {
      const x = s.line(X(spec.peak));
      ctx.fillStyle = pal.ink;
      ctx.fillRect(x - s.px / 2, box.y0, s.px, box.y1 - box.y0);
      ctx.font = font(10.5, 500);
      const label = `${spec.peak.toFixed(1)} Hz`;
      const w = tabWidth(ctx, label);
      const right = x + 4 + w < box.x1;
      tabText(ctx, label, right ? x + 4 : x - 4, box.y0 + 7, right ? 'left' : 'right');
    }
    return f < 1;
  }
  const decade = (d) => (d >= 0 ? String(Math.pow(10, d)) : (Math.pow(10, d)).toFixed(-d));

  // --- sizes follow the panel width

  new ResizeObserver(() => {
    const w = body.clientWidth - 32;
    if (w > 0) head.resize(Math.min(w, 420));
    drawSpecSoon();
  }).observe(body);

  return {
    el,
    frame,
    onShow() { renderAll(); frame(); },
    refresh() { wantKey = ''; frame(); },
    refreshTheme() { themeRev++; sceneSig = ''; updateScene(); drawSpecSoon(); },
    refreshMontage() { sceneSig = ''; renderLegend(); updateScene(); },
  };
}
