// Page state <-> URL hash. Pure encode/decode; main.js writes it with history.replaceState.

import { SENS_DEFAULT, SENS_STEPS } from './util.js';
import { encodePredict, decodePredict } from './predict.js';

export const HP_OPTIONS = [0, 0.1, 0.3, 0.5, 1, 5];
export const LP_OPTIONS = [0, 15, 30, 40, 70, 100];
export const NOTCH_OPTIONS = [0, 50, 60];

export const DEFAULTS = Object.freeze({
  ds: '', rec: '', t: null, s: null, m: '',
  hp: 0.5, lp: 70, n: 0, sens: SENS_DEFAULT, sensSet: false, neg: false,
  hide: [], lanesOff: [], onTraces: null, labelsOff: [],
  model: '', mw: false, mt: false, mf: false, mo: 0, mp: false,
  tr: null,   // trend strip rows (trends.js trendChoice): null = defaults, else letters, '-' first when hidden
  // predictions (predict.js): encoder and precision, heads shown, marks other than 0.5, heads without a strip row
  pe: '', pp: 'int8', ph: [], pm: {}, ps: [], predictSet: false,
});

// onTraces is null until the user changes it (then the page's per-kind defaults no longer apply).
const LISTS = { hide: 'hide', lanesOff: 'lanes_off', onTraces: 'on', labelsOff: 'labels_off' };

const fmtNum = (x, d = 3) => String(+(+x).toFixed(d));
const enc = (s) => encodeURIComponent(s).replace(/%2C/g, ',').replace(/%3A/g, ':').replace(/%2F/g, '/');
// List items are joined with ',' so commas inside items are escaped first.
const encItem = (s) => encodeURIComponent(s).replace(/%3A/g, ':').replace(/%2F/g, '/');

/** State object -> hash string (without '#'). Defaults are left out. */
export function encodeState(st) {
  const p = [];
  const add = (k, v) => p.push(`${k}=${v}`);
  if (st.ds) add('ds', enc(st.ds));
  if (st.rec) add('rec', enc(st.rec));
  if (st.t != null && Number.isFinite(st.t)) add('t', fmtNum(st.t));
  if (st.s != null && Number.isFinite(st.s)) add('s', fmtNum(st.s));
  if (st.m) add('m', enc(st.m));
  if (st.hp !== DEFAULTS.hp) add('hp', fmtNum(st.hp));
  if (st.lp !== DEFAULTS.lp) add('lp', fmtNum(st.lp));
  if (st.n !== DEFAULTS.n) add('n', fmtNum(st.n));
  if (st.sensSet) add('sens', fmtNum(st.sens));   // an automatic sensitivity is not part of a link
  if (st.neg) add('neg', '1');
  for (const [k, key] of Object.entries(LISTS)) {
    if (k === 'onTraces' ? Array.isArray(st[k]) : (st[k] && st[k].length)) add(key, st[k].map(encItem).join(','));
  }
  if (st.model) add('model', enc(st.model));
  if (st.mw) add('mw', '1');
  if (st.mt) add('mt', '1');
  if (st.mf) add('mf', '1');
  if (st.mp) add('mp', '1');
  if (st.mo) add('mo', fmtNum(st.mo, 4));
  if (st.tr != null && /^-?[a-z]*$/.test(st.tr)) add('tr', st.tr);
  for (const [k, v] of encodePredict(st)) add(k, v);
  return p.join('&');
}

function num(v, ok) {
  if (v == null || v === '') return null;
  const x = Number(v);
  return Number.isFinite(x) && (!ok || ok(x)) ? x : null;
}
function pick(v, options, dflt) {
  const x = num(v);
  return x != null && options.includes(x) ? x : dflt;
}

/** Hash string (with or without '#') -> full state with defaults filled in. Invalid values fall back. */
export function decodeState(hash) {
  const st = { ...DEFAULTS, hide: [], lanesOff: [], onTraces: null, labelsOff: [], ph: [], pm: {}, ps: [] };
  const h = String(hash || '').replace(/^#/, '');
  if (!h) return st;
  const raw = {};
  for (const part of h.split('&')) {
    if (!part) continue;
    const i = part.indexOf('=');
    const k = i < 0 ? part : part.slice(0, i);
    raw[k] = i < 0 ? '' : part.slice(i + 1);
  }
  const dec = (s) => { try { return decodeURIComponent(s); } catch { return s; } };
  if (raw.ds) st.ds = dec(raw.ds);
  if (raw.rec) st.rec = dec(raw.rec);
  st.t = num(raw.t, (x) => x >= 0);
  st.s = num(raw.s, (x) => x > 0);
  if (raw.m) st.m = dec(raw.m);
  st.hp = pick(raw.hp, HP_OPTIONS, DEFAULTS.hp);
  st.lp = pick(raw.lp, LP_OPTIONS, DEFAULTS.lp);
  st.n = pick(raw.n, NOTCH_OPTIONS, DEFAULTS.n);
  st.sens = pick(raw.sens, SENS_STEPS, DEFAULTS.sens);
  st.sensSet = raw.sens !== undefined && SENS_STEPS.includes(Number(raw.sens));   // chosen by the user, not automatic
  st.neg = raw.neg === '1';
  for (const [k, key] of Object.entries(LISTS)) {
    if (raw[key] !== undefined) st[k] = raw[key].split(',').filter(Boolean).map(dec);
  }
  if (raw.model) st.model = dec(raw.model);
  st.mw = raw.mw === '1';
  st.mt = raw.mt === '1';
  st.mf = raw.mf === '1';
  st.mp = raw.mp === '1';
  st.mo = num(raw.mo, (x) => x >= 0) ?? 0;
  st.tr = raw.tr !== undefined && /^-?[a-z]*$/.test(raw.tr) ? raw.tr : null;
  Object.assign(st, decodePredict(raw));
  st.predictSet = raw.pe !== undefined || raw.ph !== undefined;   // a link that names predictions wins over storage
  return st;
}
