// One layout object holds all plot geometry; every drawing and hit test reads from it, so
// shared edges line up. Edges are snapped to device pixels here, once.

export function snapper(dpr) {
  const d = dpr || 1;
  return {
    /** Round to the device-pixel grid (for edges of filled areas). */
    edge: (v) => Math.round(v * d) / d,
    /** Centre of a device pixel (for 1-device-pixel hairlines). */
    line: (v) => (Math.floor(v * d) + 0.5) / d,
    px: 1 / d,
  };
}

/** Trend strip spacing (CSS px): above every row, and extra above the first one. */
export const TREND_GAP = 4;
export const TREND_PAD_TOP = 4;

/** Gap between chains (montage `group`s), in row heights, as on a clinical page. */
export const GROUP_GAP = 0.6;

/**
 * Vertical weights of rows and the gaps between chains. A gap goes before a visible row whose group differs from
 * the previous visible row's group; it scales with the row's own weight so hiding a row eases its gap away too.
 * groups: per row group id (undefined = no gaps). Returns {before: [gap weight before row i], total}.
 */
export function rowStack(weights, groups) {
  const before = new Array(weights.length).fill(0);
  let total = 0, prevGroup, seen = false;
  for (let i = 0; i < weights.length; i++) {
    const w = weights[i];
    if (w <= 0) continue;
    const g = groups ? groups[i] : undefined;
    if (seen && groups && g !== prevGroup) { before[i] = GROUP_GAP * w; total += before[i]; }
    total += w;
    prevGroup = g; seen = true;
  }
  return { before, total };
}

/**
 * opts: {width, height, dpr, compact, nRows, rowWeights, rowGroups, lanes: [{id, h}]}
 * Returns {w, h, dpr, compact, gutter:{x0,x1}, plot:{x0,x1,w}, ruler:{y0,y1},
 *          lanes:[{id,y0,y1}], lanesBox:{y0,y1}, traces:{y0,y1,h}, rows:[{y0,y1,yc,h}],
 *          foot:{y0,y1} (the strip under the plot), trends:{x0,x1,w,y0,y1,rows:[{id,y0,y1,h,full}]},
 *          nav:{x0,x1,w,y0,y1}, navText:{y}}.
 * Without a trend strip the navigator spans the full width with side margins. The trend strip sits in the foot
 * above it and shares its x-extent exactly; while it is open both take the plot's x-extent. trendRows: [{id, h, full}] with h the row's eased height
 * including its gap above (full = the height when shown), so the strip opens and closes smoothly.
 */
export function computeLayout(opts) {
  const { width, height, dpr = 1, compact = false, nRows = 0, lanes = [] } = opts;
  const s = snapper(dpr);
  const gutterW = s.edge(opts.gutterW ?? (compact ? 46 : 76));
  const rightPad = s.edge(compact ? 4 : 8);
  const rulerH = s.edge(compact ? 24 : 28);
  const navH = s.edge(opts.navH ?? (compact ? 32 : 40));
  const navSide = s.edge(compact ? 12 : 16);
  const navTop = s.edge(compact ? 6 : 8);
  const navTextH = s.edge(compact ? 16 : 18);
  const navBottom = s.edge(compact ? 2 : 4);

  const plot = { x0: gutterW, x1: s.edge(Math.max(gutterW + 20, width - rightPad)) };
  plot.w = plot.x1 - plot.x0;

  const ruler = { y0: 0, y1: rulerH };
  let y = rulerH;
  const laneBoxes = [];
  for (const l of lanes) {
    const y0 = s.edge(y), y1 = s.edge(y + l.h);
    laneBoxes.push({ id: l.id, y0, y1 });
    y = y1;
  }
  const lanesBox = { y0: rulerH, y1: s.edge(y + (lanes.length ? 4 : 0)) };
  // Trend strip: rows with a TREND_GAP above each, plus TREND_PAD_TOP above the first (eased in with the rows).
  const tRows = opts.trendRows || [];
  let rowsH = 0;
  for (const r of tRows) rowsH += Math.max(0, r.h);
  const padTop = TREND_PAD_TOP * Math.min(1, rowsH / 12);
  const stripH = rowsH + padTop;
  const foot = { y0: s.edge(Math.max(lanesBox.y1 + 20, height - navTop - navH - navTextH - navBottom - stripH)), y1: height };
  // With the strip open, it and the navigator take the plot's x-extent, so row names sit in the gutter beside the
  // lane names; closed, the navigator spans the width. `align` eases between the two with the strip's height.
  const align = Math.min(1, rowsH / 24);
  const fx0 = s.edge(navSide + (plot.x0 - navSide) * align);
  const fx1 = s.edge(width - navSide + (plot.x1 - (width - navSide)) * align);
  const trends = { x0: fx0, x1: fx1, y0: s.edge(foot.y0 + padTop), y1: 0, rows: [] };
  trends.w = trends.x1 - trends.x0;
  let ty = foot.y0 + padTop;
  for (const r of tRows) {
    const h = Math.max(0, r.h);
    const gap = Math.min(h, TREND_GAP);
    const y0 = s.edge(ty + gap), y1 = s.edge(ty + h);
    trends.rows.push({ id: r.id, y0, y1, h: y1 - y0, full: r.full || h });
    ty += h;
  }
  trends.y1 = s.edge(foot.y0 + stripH);
  const nav = { x0: fx0, x1: fx1, y0: s.edge(trends.y1 + navTop), y1: 0 };
  nav.y1 = s.edge(nav.y0 + navH);
  nav.w = nav.x1 - nav.x0;
  const navText = { y: s.edge(nav.y1 + navTextH / 2 + 1) };
  const traces = { y0: lanesBox.y1, y1: foot.y0 };
  traces.h = traces.y1 - traces.y0;

  // Rows share the trace area by weight (1 = shown, 0 = hidden; in between while animating), with chain gaps.
  const weights = opts.rowWeights || new Array(nRows).fill(1);
  const { before, total } = rowStack(weights, opts.rowGroups);
  const pad = 4;   // keep the first and last traces off the ruler and the foot
  const inner = Math.max(1, traces.h - 2 * pad);
  const rows = [];
  let acc = 0;
  for (let i = 0; i < weights.length; i++) {
    acc += before[i];
    const y0 = s.edge(traces.y0 + pad + (total ? (acc * inner) / total : 0));
    acc += weights[i];
    const y1 = s.edge(traces.y0 + pad + (total ? (acc * inner) / total : 0));
    rows.push({ y0, y1, h: y1 - y0, yc: (y0 + y1) / 2 });
  }
  return {
    w: width, h: height, dpr, compact,
    gutter: { x0: 0, x1: gutterW }, plot, ruler, lanes: laneBoxes, lanesBox, traces, rows, foot, trends, nav, navText,
    rowH: total > 0 ? inner / total : traces.h,
  };
}

/** Time -> x in CSS pixels for view {t0, span}. */
export const xOf = (L, v, t) => L.plot.x0 + ((t - v.t0) / v.span) * L.plot.w;
/** x -> time. */
export const tOf = (L, v, x) => v.t0 + ((x - L.plot.x0) / L.plot.w) * v.span;
/** Navigator: time -> x across the whole recording. */
export const navX = (L, duration, t) => L.nav.x0 + (t / duration) * L.nav.w;
export const navT = (L, duration, x) => ((x - L.nav.x0) / L.nav.w) * duration;

/** Which region a point is in: 'nav' | 'trends' | 'ruler' | 'lane' | 'gutter' | 'plot' | null, with row / lane
 * index (for 'trends': the id of the strip row under the point, or the nearest one). */
export function hitRegion(L, x, y) {
  if (y >= L.nav.y0 - 4 && y <= L.nav.y1 + 4 && x >= L.nav.x0 - 6 && x <= L.nav.x1 + 6) return { region: 'nav' };
  const tr = L.trends;
  if (tr && tr.rows.length && y >= tr.y0 - 2 && y < L.nav.y0 - 4 && x >= tr.x0 - 6 && x <= tr.x1 + 6) {
    let best = null, bd = Infinity;
    for (const r of tr.rows) {
      if (r.h < 1) continue;
      const d = y < r.y0 ? r.y0 - y : y >= r.y1 ? y - r.y1 + 1 : 0;
      if (d < bd) { bd = d; best = r; }
    }
    if (best) return { region: 'trends', id: best.id, row: best };
  }
  if (y >= L.foot.y0) return { region: null };
  if (y < L.ruler.y1) return { region: 'ruler' };
  for (let i = 0; i < L.lanes.length; i++) {
    const l = L.lanes[i];
    if (y >= l.y0 && y < l.y1) return { region: x < L.plot.x0 ? 'lane-label' : 'lane', lane: i, id: l.id };
  }
  if (y >= L.traces.y0 && y < L.traces.y1) {
    let row = -1;
    for (let i = 0; i < L.rows.length; i++) if (L.rows[i].h > 0 && y >= L.rows[i].y0 && y < L.rows[i].y1) { row = i; break; }
    return { region: x < L.plot.x0 ? 'gutter' : 'plot', row };
  }
  if (y >= L.lanesBox.y0 && y < L.lanesBox.y1) return { region: 'plot', row: -1 };
  return { region: null };
}

// ---------------------------------------------------------------------------
// Side panels

export const PANEL_LIMITS = { left: { min: 200, max: 480, def: 260 }, right: { min: 280, max: 560, def: 320 } };
export const MIN_PLOT_W = 320;

/**
 * Width for a side panel being dragged: clamped to its limits and never so wide that the plot gets under
 * MIN_PLOT_W. `others` is the width taken by everything else in the row (the other panel when it is beside the
 * plot, 0 when panels float). If even the minimum leaves less than MIN_PLOT_W, the minimum wins.
 */
export function clampPanelWidth(side, want, windowW, others = 0) {
  const lim = PANEL_LIMITS[side];
  const room = windowW - others - MIN_PLOT_W;
  const max = Math.max(lim.min, Math.min(lim.max, room));
  const w = Number.isFinite(want) ? want : lim.def;
  return Math.round(Math.min(max, Math.max(lim.min, w)));
}
