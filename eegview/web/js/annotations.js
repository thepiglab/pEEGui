// Annotation logic: colours, range queries, navigation. Pure; drawing lives in plot.js.

import { lowerBound, mixColors, clamp } from './util.js';

export const STAGE_ORDER = ['W', 'R', 'N1', 'N2', 'N3'];

/** Map common sleep-stage spellings to W, R, N1, N2, N3 (or null). */
export function normStage(label) {
  const s = String(label).toUpperCase().replace(/^SLEEP[\s_]*STAGE[\s_]*/, '').replace(/\s+/g, '');
  if (s === 'W' || s === 'WAKE' || s === 'AWAKE') return 'W';
  if (s === 'R' || s === 'REM') return 'R';
  if (s === 'N1' || s === 'S1' || s === '1') return 'N1';
  if (s === 'N2' || s === 'S2' || s === '2') return 'N2';
  if (s === 'N3' || s === 'N4' || s === 'S3' || s === 'S4' || s === '3' || s === '4') return 'N3';
  return null;
}

/**
 * Assign colours: a fixed categorical palette per label in order of first appearance across all
 * tracks (stable across tracks), and the fixed stage colours for labels of `stages` tracks.
 * palette: [hex...]; stageColors: {W, R, N1, N2, N3, other}. Returns Map label -> hex.
 */
export function assignColors(tracks, palette, stageColors, pinned = null, concept = (l) => l) {
  const map = new Map();
  // pinned: concept -> palette index, so a concept (seizure, LPD, ...) has the same hue in the expert's lanes and
  // the model's; unpinned labels take the remaining colours in order.
  // Only the pinned colours of concepts these tracks name are held back.
  const reserved = new Set();
  if (pinned) {
    for (const tr of tracks) {
      if (tr.kind === 'stages') continue;
      for (const lab of [...(tr.labels || []), ...(tr.items || []).map((it) => it.label)]) {
        const pin = pinned.get(concept(lab));
        if (pin != null) reserved.add(pin);
      }
    }
  }
  let next = 0;
  const take = () => {
    if (reserved.size >= palette.length) return palette[next++ % palette.length];
    while (reserved.has(next % palette.length)) next++;
    return palette[next++ % palette.length];
  };
  for (const tr of tracks) {
    const labels = [...(tr.labels || [])];
    for (const it of tr.items || []) if (!labels.includes(it.label)) labels.push(it.label);
    for (const lab of labels) {
      if (tr.kind === 'stages') {
        const st = normStage(lab);
        map.set(stageKey(lab), st ? stageColors[st] : stageColors.other);
        continue;
      }
      if (map.has(lab)) continue;
      const pin = pinned ? pinned.get(concept(lab)) : undefined;
      map.set(lab, pin != null ? palette[pin % palette.length] : take());
    }
  }
  return map;
}
/** Stage labels get their own key space so a stage "W" never collides with an event "W". */
export const stageKey = (label) => '\u0000stage:' + label;
export const colorKey = (track, label) => (track.kind === 'stages' ? stageKey(label) : label);

/** Prepare a track for fast queries (adds maxDur). Returns the same object. */
export function prepareTrack(tr) {
  let maxDur = 0;
  for (const it of tr.items) maxDur = Math.max(maxDur, (it.t1 ?? it.t0) - it.t0);
  tr.maxDur = maxDur;
  tr.items.forEach((it, i) => { it._i = i; if (it.t1 == null) it.t1 = it.t0; });
  return tr;
}

/** Items of a (prepared) track overlapping [t0, t1]; instants count when t0 <= t <= t1. */
export function itemsInRange(tr, t0, t1) {
  const items = tr.items;
  const start = lowerBound(items, t0 - tr.maxDur - 1e-9, (it) => it.t0);
  const out = [];
  for (let i = start; i < items.length; i++) {
    const it = items[i];
    if (it.t0 > t1) break;
    if (it.t1 >= t0) out.push(it);
  }
  return out;
}

/** Items covering time t (instants within `tol` seconds). */
export function itemsAt(tr, t, tol = 0) {
  return itemsInRange(tr, t - tol, t + tol).filter((it) =>
    it.t1 > it.t0 ? (it.t0 <= t && t < it.t1) || Math.abs(it.t0 - t) <= tol : Math.abs(it.t0 - t) <= tol);
}

/** Colour of a votes item: label colours mixed in linear light by vote share. */
export function voteColor(track, item, colors) {
  const v = item.votes || [];
  const hexes = track.labels.map((l) => colors.get(l));
  return mixColors(hexes, v) || colors.get(item.label) || '#888888';
}

/** Vote shares as [{label, count, share}] in label order, zeros dropped. */
export function voteShares(track, item) {
  const v = item.votes || [];
  const total = v.reduce((a, b) => a + (b || 0), 0);
  return track.labels.map((label, i) => ({ label, count: v[i] || 0, share: total ? (v[i] || 0) / total : 0 }))
    .filter((s) => s.count > 0);
}

/**
 * Next (dir = 1) or previous (dir = -1) item start after/before time t among `tracks`
 * (with each track's label filter `isOn(track, label)`). Returns {track, item} or null.
 */
export function stepItem(tracks, t, dir, isOn = () => true, eps = 1e-3) {
  let best = null;
  for (const tr of tracks) {
    const items = tr.items;
    if (dir > 0) {
      for (let i = lowerBound(items, t + eps, (it) => it.t0); i < items.length; i++) {
        if (!isOn(tr, items[i].label)) continue;
        if (!best || items[i].t0 < best.item.t0) best = { track: tr, item: items[i] };
        break;
      }
    } else {
      for (let i = lowerBound(items, t - eps, (it) => it.t0) - 1; i >= 0; i--) {
        if (!isOn(tr, items[i].label)) continue;
        if (!best || items[i].t0 > best.item.t0) best = { track: tr, item: items[i] };
        break;
      }
    }
  }
  return best;
}

/**
 * View that frames an item with context: keep the current span if the item fills at most 60% of it,
 * else widen so it does; centre the item. Instants keep the span.
 */
export function frameItem(item, curSpan, minSpan, duration) {
  const d = Math.max(0, item.t1 - item.t0);
  let span = curSpan;
  if (d > 0.6 * curSpan) span = d / 0.6;
  span = clamp(span, minSpan, duration);
  const c = (item.t0 + item.t1) / 2;
  const t0 = clamp(c - span / 2, 0, Math.max(0, duration - span));
  return { t0, span };
}

/** Lane height for a track. */
export function laneHeight(tr, compact) {
  if (tr.kind === 'stages') return compact ? 32 : 36;
  return compact ? 14 : 18;
}

/** Row in a stages lane (0 = top) for a label, following the track's `labels` order. */
export function stageRow(tr, label) {
  const i = tr.labels.indexOf(label);
  return i < 0 ? tr.labels.length - 1 : i;
}

/** Flattened, sortable list of all items: [{track, item, t0, t1, label, channel}]. */
export function flattenItems(tracks) {
  const out = [];
  for (const tr of tracks) for (const it of tr.items) {
    out.push({ track: tr, item: it, t0: it.t0, t1: it.t1, label: it.label, channel: it.channel || '' });
  }
  return out;
}

export function sortItems(list, key, asc = true) {
  const k = {
    time: (a, b) => a.t0 - b.t0 || a.t1 - b.t1,
    label: (a, b) => a.label.localeCompare(b.label) || a.t0 - b.t0,
    channel: (a, b) => a.channel.localeCompare(b.channel) || a.t0 - b.t0,
    track: (a, b) => a.track.name.localeCompare(b.track.name) || a.t0 - b.t0,
  }[key] || ((a, b) => a.t0 - b.t0);
  const s = [...list].sort(k);
  return asc ? s : s.reverse();
}
