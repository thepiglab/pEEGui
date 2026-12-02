// Pure helpers: numbers, time formatting, ruler ticks, colour maths.
// No DOM access here, so everything can be tested under node.

export const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
export const lerp = (a, b, f) => a + (b - a) * f;
export const smoothstep = (e0, e1, x) => {
  const f = clamp((x - e0) / (e1 - e0), 0, 1);
  return f * f * (3 - 2 * f);
};
export const easeInOutCubic = (f) => (f < 0.5 ? 4 * f * f * f : 1 - Math.pow(-2 * f + 2, 3) / 2);
export const easeOutCubic = (f) => 1 - Math.pow(1 - f, 3);

/** Index of the first element of a sorted array `a` (by `key`) that is >= x. */
export function lowerBound(a, x, key = (v) => v) {
  let lo = 0, hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (key(a[mid]) < x) lo = mid + 1; else hi = mid;
  }
  return lo;
}

// ---------------------------------------------------------------------------
// Time formatting

function pad2(n) { return n < 10 ? '0' + n : String(n); }

/** Number of decimals needed to show times on a grid of `step` seconds. */
export function decimalsFor(step) {
  if (!(step > 0) || step >= 1) return 0;
  return clamp(Math.ceil(-Math.log10(step) - 1e-9), 0, 6);
}

/**
 * Seconds as m:ss or h:mm:ss (h:mm:ss when `long` is true or t >= 1 h), with `dec` decimals.
 * Negative values get a leading minus.
 */
export function formatTime(t, dec = 0, long = false) {
  if (!Number.isFinite(t)) return '';
  const neg = t < 0;
  let a = Math.abs(t);
  const scale = Math.pow(10, dec);
  a = Math.round(a * scale) / scale;           // round once, then split
  let whole = Math.floor(a + 1e-9);
  let frac = a - whole;
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  const s = whole % 60;
  let fs = '';
  if (dec > 0) fs = '.' + Math.round(frac * scale).toString().padStart(dec, '0').slice(0, dec);
  const out = (h > 0 || long)
    ? `${h}:${pad2(m)}:${pad2(s)}${fs}`
    : `${m}:${pad2(s)}${fs}`;
  return neg ? '−' + out : out;
}

/** Zero-padded hh:mm:ss with `dec` decimals ("00:01:03.5"), as on the ruler and navigator. */
export function formatHMS(t, dec = 0) {
  if (!Number.isFinite(t)) return '';
  const neg = t < 0;
  const scale = Math.pow(10, dec);
  const a = Math.round(Math.abs(t) * scale) / scale;
  const whole = Math.floor(a + 1e-9);
  const h = Math.floor(whole / 3600), m = Math.floor((whole % 3600) / 60), s = whole % 60;
  let fs = '';
  if (dec > 0) fs = '.' + Math.round((a - whole) * scale).toString().padStart(dec, '0').slice(0, dec);
  return (neg ? '\u2212' : '') + `${pad2(h)}:${pad2(m)}:${pad2(s)}${fs}`;
}

/** Filter summary for the top bar: "0.5\u201370 Hz", "0.5\u201370 Hz \u00b7 notch 60", "Off". */
export function filterSummary(hp, lp, notch) {
  let band = '';
  if (hp && lp) band = `${hp}\u2013${lp} Hz`;
  else if (hp) band = `> ${hp} Hz`;
  else if (lp) band = `< ${lp} Hz`;
  const parts = [];
  if (band) parts.push(band);
  if (notch) parts.push(`notch ${notch}`);
  return parts.length ? parts.join(' \u00b7 ') : 'Off';
}

/** Span label for the Page menu: presets read "10 s", "1 min", "1 h", "All"; anything else as formatSpan. */
export function pageLabel(span, duration) {
  if (duration && Math.abs(span - duration) <= 1e-3 * duration) return 'All';
  for (const [v, l] of [[10, '10 s'], [30, '30 s'], [60, '1 min'], [300, '5 min'], [3600, '1 h']]) {
    if (Math.abs(span - v) <= 1e-3 * v) return l;
  }
  return formatSpan(span);
}

/** How old a listing is, in relative words only (no dates): '' under a day, else "listed 3 days ago". */
export function listedAgo(ageS) {
  if (!(ageS >= 86400)) return '';
  const d = Math.floor(ageS / 86400);
  if (d < 14) return `listed ${d} day${d === 1 ? '' : 's'} ago`;
  const w = Math.floor(d / 7);
  if (d < 60) return `listed ${w} weeks ago`;
  return `listed ${Math.floor(d / 30)} months ago`;
}

/** Duration in a compact human form: "45 s", "12 min", "1 h 05 min". */
export function formatDuration(sec) {
  if (sec == null || !Number.isFinite(sec)) return '';
  if (sec < 60) return `${Math.round(sec)} s`;
  if (sec < 3600) {
    const m = Math.floor(sec / 60), s = Math.round(sec % 60);
    return s && m < 10 ? `${m} min ${pad2(s)} s` : `${Math.round(sec / 60)} min`;
  }
  const h = Math.floor(sec / 3600), m = Math.round((sec % 3600) / 60);
  return m === 60 ? `${h + 1} h 00 min` : `${h} h ${pad2(m)} min`;
}

/** Span label for presets / readouts: "500 ms", "10 s", "5 min", "1 h". */
export function formatSpan(sec) {
  if (sec < 1) return `${Math.round(sec * 1000)} ms`;
  if (sec < 60) return `${+sec.toFixed(sec < 10 ? 1 : 0)} s`;
  if (sec < 3600) return `${+(sec / 60).toFixed(sec < 600 ? 1 : 0)} min`;
  return `${+(sec / 3600).toFixed(1)} h`;
}

/**
 * Parse the time of day out of a recording `start` such as "2076-11-06T11:42:54.5".
 * Returns seconds since midnight, or null. The date part is deliberately ignored.
 */
export function parseClock(start) {
  if (typeof start !== 'string') return null;
  const m = /(?:^|T|\s)(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?/.exec(start);
  if (!m) return null;
  return (+m[1]) * 3600 + (+m[2]) * 60 + (m[3] ? +m[3] : 0);
}

/** Clock time of day hh:mm:ss(.d) for `t` seconds after a start of `clock0` s past midnight. */
export function formatClock(clock0, t, dec = 0) {
  if (clock0 == null || !Number.isFinite(t)) return '';
  let c = (clock0 + t) % 86400;
  if (c < 0) c += 86400;
  const scale = Math.pow(10, dec);
  c = Math.round(c * scale) / scale;
  if (c >= 86400) c -= 86400;
  const h = Math.floor(c / 3600), m = Math.floor((c % 3600) / 60), s = Math.floor(c % 60);
  let fs = '';
  if (dec > 0) fs = '.' + Math.round((c - Math.floor(c)) * scale).toString().padStart(dec, '0').slice(0, dec);
  return `${pad2(h)}:${pad2(m)}:${pad2(s)}${fs}`;
}

// ---------------------------------------------------------------------------
// Ruler ticks

// 1-2-5 below a second; above a second, steps that read well as m:ss and h:mm:ss.
const TICK_STEPS = [
  0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5,
  1, 2, 5, 10, 15, 30,
  60, 120, 300, 600, 900, 1800,
  3600, 7200, 10800, 21600, 43200, 86400,
];
// Minor subdivision for each major step.
function minorFor(step) {
  const lead = step / Math.pow(10, Math.floor(Math.log10(step) + 1e-9));
  if (step >= 1) {
    const table = { 1: 0.2, 2: 0.5, 5: 1, 10: 2, 15: 5, 30: 5, 60: 10, 120: 30, 300: 60, 600: 120,
      900: 300, 1800: 300, 3600: 600, 7200: 1800, 10800: 3600, 21600: 3600, 43200: 10800, 86400: 21600 };
    return table[step] ?? step / 5;
  }
  return lead === 2 ? step / 4 : step / 5;
}

/** All tick steps, exported for tests. */
export const tickSteps = TICK_STEPS;

/**
 * Choose ruler ticks for [t0, t0 + span] drawn over `widthPx` CSS pixels.
 * `minLabelPx` is the minimum spacing between labelled ticks.
 * Returns {step, minor, dec, major: [t...], minorTicks: [t...]}.
 */
export function chooseTicks(t0, span, widthPx, minLabelPx = 72) {
  const pxPerSec = widthPx / span;
  let step = TICK_STEPS[TICK_STEPS.length - 1];
  for (const s of TICK_STEPS) { if (s * pxPerSec >= minLabelPx) { step = s; break; } }
  const minor = minorFor(step);
  const dec = decimalsFor(step);
  const major = [], minorTicks = [];
  const t1 = t0 + span;
  const eps = step * 1e-6;
  // Integer multiples avoid accumulated floating error.
  const kMin = Math.ceil((t0 - eps) / minor), kMax = Math.floor((t1 + eps) / minor);
  const ratio = Math.round(step / minor);
  if (kMax - kMin < 20000) {
    for (let k = kMin; k <= kMax; k++) {
      const t = k * minor;
      if (k % ratio === 0) major.push(t); else minorTicks.push(t);
    }
  }
  return { step, minor, dec, major, minorTicks };
}

// ---------------------------------------------------------------------------
// Sensitivity steps (uV per row height). 1-2-5 from 1 to 2000, with the clinical 70 added.
export const SENS_STEPS = [1, 2, 5, 10, 20, 50, 70, 100, 200, 500, 1000, 2000];
export const SENS_DEFAULT = 70;
/**
 * A starting sensitivity for a recording: the step at which a typical EEG channel's larger swings (its robust
 * amplitude `scale`, in uV) take about half a row, so adult, paediatric and neonatal recordings all open readable.
 */
export function autoSens(scales) {
  const v = scales.filter((x) => x > 0 && Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return SENS_DEFAULT;
  const want = clamp(2 * v[v.length >> 1], 10, 500);
  let best = SENS_DEFAULT, err = Infinity;
  for (const st of SENS_STEPS) { const e = Math.abs(Math.log(st / want)); if (e < err) { err = e; best = st; } }
  return best;
}
export function stepSens(cur, dir) {
  let i = SENS_STEPS.indexOf(cur);
  if (i < 0) i = clamp(lowerBound(SENS_STEPS, cur), 0, SENS_STEPS.length - 1);
  return SENS_STEPS[clamp(i + dir, 0, SENS_STEPS.length - 1)];
}

/** A round scale-bar value (1-2-5) no taller than `maxPx` at `pxPerUnit`. */
export function scaleBarValue(pxPerUnit, maxPx) {
  const maxVal = maxPx / pxPerUnit;
  if (!(maxVal > 0) || !Number.isFinite(maxVal)) return null;
  const p = Math.pow(10, Math.floor(Math.log10(maxVal)));
  for (const m of [5, 2, 1]) if (m * p <= maxVal) return m * p;
  return p;
}

// ---------------------------------------------------------------------------
// Colour

export function hexToRgb(hex) {
  let h = hex.trim().replace('#', '');
  if (h.length === 3) h = h.split('').map((c) => c + c).join('');
  const n = parseInt(h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
export function rgbToHex([r, g, b]) {
  const c = (v) => clamp(Math.round(v), 0, 255).toString(16).padStart(2, '0');
  return '#' + c(r) + c(g) + c(b);
}
export function rgba(hexOrRgb, a) {
  const [r, g, b] = typeof hexOrRgb === 'string' ? hexToRgb(hexOrRgb) : hexOrRgb;
  return `rgba(${Math.round(r)},${Math.round(g)},${Math.round(b)},${+a.toFixed(4)})`;
}
const toLin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
const fromLin = (c) => 255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055);

/** Mix colours (hex) with weights in linear light. Returns hex. */
export function mixColors(hexes, weights) {
  let sum = 0; const acc = [0, 0, 0];
  hexes.forEach((h, i) => {
    const w = weights[i] || 0; if (w <= 0) return;
    const rgb = hexToRgb(h);
    for (let k = 0; k < 3; k++) acc[k] += toLin(rgb[k]) * w;
    sum += w;
  });
  if (sum <= 0) return null;
  return rgbToHex(acc.map((v) => fromLin(v / sum)));
}

/** OKLCH (L 0..1, C, h degrees) to sRGB 0..255, clipped. */
export function oklchToRgb(L, C, hDeg) {
  const h = hDeg * Math.PI / 180;
  const a = C * Math.cos(h), b = C * Math.sin(h);
  const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = L - 0.0894841775 * a - 1.2914855480 * b;
  const l = l_ ** 3, m = m_ ** 3, s = s_ ** 3;
  const r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
  const g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
  const bb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
  return [r, g, bb].map((c) => clamp(fromLin(clamp(c, 0, 1)), 0, 255));
}

/**
 * A single-hue ramp, perceptually even in lightness (OKLCH), as `n` hex stops.
 * Light theme: pale to deep; dark theme: deep to bright.
 */
export function makeRamp(n, hue, dark) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const f = n === 1 ? 1 : i / (n - 1);
    const L = dark ? lerp(0.32, 0.88, f) : lerp(0.93, 0.42, f);
    const C = lerp(0.03, 0.15, Math.sin(f * Math.PI / 2));
    out.push(rgbToHex(oklchToRgb(L, C, hue)));
  }
  return out;
}

/** Throttle `fn` to at most once every `ms`, always running the last call. */
export function throttle(fn, ms, now = () => Date.now()) {
  let last = 0, timer = null, pendingArgs = null;
  return (...args) => {
    pendingArgs = args;
    const t = now();
    const wait = last + ms - t;
    if (wait <= 0 && !timer) { last = t; fn(...pendingArgs); pendingArgs = null; return; }
    if (!timer) {
      timer = setTimeout(() => { timer = null; last = now(); if (pendingArgs) { fn(...pendingArgs); pendingArgs = null; } }, Math.max(0, wait));
    }
  };
}

export function debounce(fn, ms) {
  let timer = null;
  const d = (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), ms); };
  d.cancel = () => clearTimeout(timer);
  return d;
}
