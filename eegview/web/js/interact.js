// Canvas gestures and keyboard: pan with inertia, wheel / pinch zoom about the pointer,
// double-click / double-tap zoom, navigator drag/resize, trend strip click/drag, lane clicks, gutter solo, cursor,
// shift-drag measurement selection.

import { hitRegion, tOf, xOf, navT } from './layout.js';
import { hitAnnotation, hitModelWindow, hitPrediction, isPredRow } from './plot.js';
import { clamp } from './util.js';

const TAP_SLOP = { mouse: 4, pen: 6, touch: 8 };
const SEL_EDGE_PX = 5;

export function bindCanvas(app) {
  const canvas = app.ui.canvas;
  const pointers = new Map();     // pointerId -> {x, y}
  let g = null;                   // current gesture
  let lastTap = null;             // for double-tap
  const samples = [];             // [{t, x}] for fling velocity

  const local = (e) => {
    const r = canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const ready = () => app.L && app.rec;

  function setCursorMouse(p) {
    const L = app.L;
    if (!L) return;
    const inside = p.x >= L.plot.x0 && p.x <= L.plot.x1 && p.y >= L.ruler.y0 && p.y < L.traces.y1;
    app.cursor = inside ? { kind: 'mouse', x: p.x, y: p.y, t: null } : { kind: null, x: null, y: null, t: null };
  }

  /** Which selection edge (0 = start, 1 = end) is under x in the traces, or -1. */
  function selEdgeAt(x) {
    const sel = app.sel, L = app.L;
    if (!sel || !L) return -1;
    const v = app.view.disp;
    const da = Math.abs(x - xOf(L, v, sel.t0)), db = Math.abs(x - xOf(L, v, sel.t1));
    if (Math.min(da, db) > SEL_EDGE_PX) return -1;
    return da <= db ? 0 : 1;
  }
  function selChanged() {
    app.sections.refreshMeasures && app.sections.refreshMeasures();
  }
  function clearSel() {
    if (!app.sel) return;
    app.sel = null;
    selChanged();
    app.invalidate();
  }
  app.clearSelection = clearSel;

  function trendHoverAt(p, hit) {
    const T = app.L.trends;
    if (!hit || hit.region !== 'trends' || p.x < T.x0 || p.x > T.x1) return null;
    const r = hit.row;
    return { x: p.x, id: hit.id, fy: r && r.h > 0 ? clamp((r.y1 - p.y) / r.h, 0, 1) : 0.5 };
  }

  function hover(p) {
    const L = app.L;
    const hit = hitRegion(L, p.x, p.y);
    app.trendHover = trendHoverAt(p, hit);
    // The strip's row names explain themselves in a tooltip.
    let tip = hit.region === 'trends' && app.trendLabelX && p.x <= app.trendLabelX && app.trendTip && !isPredRow(hit.id) ? app.trendTip(hit.id) : '';
    // A model lane's name explains which head and which encoder drew it.
    if (app.pred && ((hit.region === 'lane-label' && isPredRow(hit.id)) || (hit.region === 'trends' && isPredRow(hit.id) && p.x < L.trends.x0))) tip = app.pred.laneTip(hit.id);
    if (canvas.title !== tip) canvas.title = tip;
    const row = hit.region === 'gutter' ? hit.row : -1;
    const ann = hit.region === 'lane' ? hitAnnotation(L, app.view.disp, app.ann, p.x, p.y) : null;
    const modelCell = hit.region === 'lane' && hit.id === 'model';
    const predCell = hit.region === 'lane' && isPredRow(hit.id);
    if (row !== app.hover.row || (ann && ann.item) !== (app.hover.ann && app.hover.ann.item)) {
      app.hover = { row, ann };
    }
    let cur = 'crosshair';
    if (hit.region === 'nav') cur = navCursor(p.x);
    else if (hit.region === 'trends') {
      const r = app.trendRetry;
      cur = r && p.x >= r.x0 && p.x <= r.x1 && p.y >= r.y0 && p.y <= r.y1 ? 'pointer'
        : app.navHandle && p.x > app.navHandle.hx0 && p.x < app.navHandle.hx1 ? 'grab' : 'pointer';
    } else if (hit.region === 'plot' && selEdgeAt(p.x) >= 0) cur = 'ew-resize';
    else if (row >= 0 || ann || predCell || (modelCell && app.model && app.model.weights)) cur = 'pointer';
    else if (hit.region === 'gutter') cur = 'default';
    canvas.style.cursor = cur;
  }
  function navCursor(x) {
    const nh = app.navHandle;
    if (!nh) return 'pointer';
    const tol = 6;
    if (Math.abs(x - nh.hx0) <= tol || Math.abs(x - nh.hx1) <= tol) return 'ew-resize';
    if (x > nh.hx0 && x < nh.hx1) return 'grab';
    return 'pointer';
  }

  canvas.addEventListener('pointerdown', (e) => {
    if (!ready()) return;
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    canvas.focus({ preventScroll: true });
    const p = local(e);
    pointers.set(e.pointerId, p);
    canvas.setPointerCapture(e.pointerId);
    const L = app.L, v = app.view.disp;
    if (pointers.size === 2) {
      // Two fingers: pinch about the midpoint.
      const [a, b] = [...pointers.values()];
      const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
      app.view.stop();
      g = { kind: 'pinch', d0: Math.max(10, Math.hypot(a.x - b.x, a.y - b.y)), span0: v.span,
        tMid: tOf(L, v, mid.x) };
      return;
    }
    if (pointers.size > 2) return;
    const hit = hitRegion(L, p.x, p.y);
    const base = { x0: p.x, y0: p.y, t: e.timeStamp, type: e.pointerType, hit, moved: false };
    if (hit.region === 'trends') {
      const rr = app.trendRetry;
      if (rr && p.x >= rr.x0 && p.x <= rr.x1 && p.y >= rr.y0 && p.y <= rr.y1) { app.trendStore.retry(); return; }
      // Like the navigator, without the edge handles: inside the page drags it, elsewhere jumps there.
      const nh = app.navHandle || { hx0: 0, hx1: 0 };
      const dur = app.rec.duration_s;
      app.view.stop();
      app.navActive = true;
      if (p.x > nh.hx0 && p.x < nh.hx1) g = { ...base, kind: 'nav-move', grab: navT(L, dur, p.x) - v.t0, strip: true };
      else {
        app.view.set(navT(L, dur, p.x) - v.span / 2, v.span, 'tween', { ms: 360 });
        g = { ...base, kind: 'nav-move', grab: v.span / 2, jumped: true, strip: true };
      }
      canvas.style.cursor = 'grabbing';
      app.invalidate();
      return;
    }
    if (e.pointerType === 'mouse' && (hit.region === 'plot' || hit.region === 'gutter')) {
      const edge = hit.region === 'plot' ? selEdgeAt(p.x) : -1;
      if (e.shiftKey && hit.region === 'plot') {
        // Measure: a new selection from here, on the row the drag started on.
        app.view.stop();
        const t = clamp(tOf(L, v, p.x), 0, app.rec.duration_s);
        g = { ...base, kind: 'sel', anchor: t, row: hit.row >= 0 ? hit.row : null };
        app.sel = { t0: t, t1: t, row: g.row };
        app.invalidate();
        return;
      }
      if (edge >= 0) {
        app.view.stop();
        g = { ...base, kind: 'sel', anchor: edge === 0 ? app.sel.t1 : app.sel.t0, row: app.sel.row };
        app.invalidate();
        return;
      }
    }
    if (hit.region === 'nav') {
      const nh = app.navHandle || { hx0: 0, hx1: 0 };
      const tol = e.pointerType === 'touch' ? 14 : 6;
      const dur = app.rec.duration_s;
      app.view.stop();
      app.navActive = true;
      const inHandle = p.x > nh.hx0 && p.x < nh.hx1;
      if (Math.abs(p.x - nh.hx0) <= tol && !(inHandle && nh.hx1 - nh.hx0 < 3 * tol && p.x > (nh.hx0 + nh.hx1) / 2)) {
        g = { ...base, kind: 'nav-l', t1: v.t0 + v.span };
      } else if (Math.abs(p.x - nh.hx1) <= tol) {
        g = { ...base, kind: 'nav-r', t0: v.t0 };
      } else if (inHandle) {
        g = { ...base, kind: 'nav-move', grab: navT(L, dur, p.x) - v.t0 };
      } else {
        // Jump there (animated), then keep dragging from the handle's centre.
        const t = navT(L, dur, p.x);
        app.view.set(t - v.span / 2, v.span, 'tween', { ms: 360 });
        g = { ...base, kind: 'nav-move', grab: v.span / 2, jumped: true };
      }
      app.invalidate();
      return;
    }
    app.view.stop();
    samples.length = 0;
    samples.push({ t: e.timeStamp, x: p.x });
    g = { ...base, kind: 'press', t0: v.t0, span: v.span };
    app.invalidate();
  });

  canvas.addEventListener('pointermove', (e) => {
    if (!ready()) return;
    const p = local(e);
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, p);
    const L = app.L;
    // A mouse gesture whose pointerup was lost (left the window, devtools): end it, no fling.
    if (g && e.pointerType === 'mouse' && e.buttons === 0 && g.kind !== 'pinch') {
      pointers.delete(e.pointerId);
      if (g.kind.startsWith('nav')) app.navActive = false;
      g = null;
    }
    if (!g) {
      if (e.pointerType === 'mouse') { setCursorMouse(p); hover(p); app.invalidate(); }
      return;
    }
    const dur = app.rec.duration_s;
    if (g.kind === 'sel') {
      const t = clamp(tOf(L, app.view.disp, clamp(p.x, L.plot.x0, L.plot.x1)), 0, dur);
      app.sel = { t0: Math.min(g.anchor, t), t1: Math.max(g.anchor, t), row: g.row };
      g.moved = true;
      if (e.pointerType === 'mouse') setCursorMouse(p);
      app.invalidate();
      return;
    }
    if (g.strip && e.pointerType === 'mouse') app.trendHover = trendHoverAt(p, hitRegion(L, p.x, clamp(p.y, L.trends.y0, L.trends.y1 - 1)));
    if (g.kind === 'pinch' && pointers.size >= 2) {
      const [a, b] = [...pointers.values()];
      const d = Math.max(10, Math.hypot(a.x - b.x, a.y - b.y));
      const midX = (a.x + b.x) / 2;
      const span = clamp(g.span0 * g.d0 / d, app.view.minSpan, dur);
      const fx = (midX - L.plot.x0) / L.plot.w;
      app.view.set(g.tMid - fx * span, span, 'none');
      app.invalidate();
      return;
    }
    if (g.kind === 'nav-move') {
      if (g.jumped && Math.abs(p.x - g.x0) < 3) return;
      g.jumped = false;
      const t = navT(L, dur, p.x) - g.grab;
      app.view.set(t, app.view.disp.span, 'none');
      app.invalidate();
      return;
    }
    if (g.kind === 'nav-l' || g.kind === 'nav-r') {
      const t = clamp(navT(L, dur, p.x), 0, dur);
      const minS = app.view.minSpan;
      if (g.kind === 'nav-l') { const a = Math.min(t, g.t1 - minS); app.view.set(a, g.t1 - a, 'none'); }
      else { const b = Math.max(t, g.t0 + minS); app.view.set(g.t0, b - g.t0, 'none'); }
      app.invalidate();
      return;
    }
    if (g.kind === 'press' || g.kind === 'pan') {
      const slop = TAP_SLOP[g.type] || 4;
      if (g.kind === 'press' && Math.hypot(p.x - g.x0, p.y - g.y0) > slop) {
        g.kind = 'pan';
        g.x0 = p.x;                      // start without a jump of the slop distance
        g.t0 = app.view.disp.t0;
      }
      if (g.kind === 'pan') {
        app.view.drag(g.t0 - ((p.x - g.x0) / L.plot.w) * g.span);
        samples.push({ t: e.timeStamp, x: p.x });
        while (samples.length > 2 && e.timeStamp - samples[0].t > 100) samples.shift();
        if (e.pointerType === 'mouse') setCursorMouse(p);
        app.invalidate();
      }
    }
  });

  function end(e, cancelled = false) {
    if (!pointers.has(e.pointerId)) return;
    pointers.delete(e.pointerId);
    if (!g) return;
    const L = app.L;
    const p = local(e);
    if (g.kind === 'pinch') {
      if (pointers.size === 1) {
        // Continue as a one-finger pan from the remaining finger.
        const q = [...pointers.values()][0];
        g = { kind: 'pan', x0: q.x, y0: q.y, t0: app.view.disp.t0, span: app.view.disp.span, type: 'touch' };
        samples.length = 0;
      } else g = null;
      return;
    }
    if (g.kind === 'sel') {
      g = null;
      const sel = app.sel;
      // Too short to be a measurement (a shift-click): nothing selected.
      if (sel && (xOf(L, app.view.disp, sel.t1) - xOf(L, app.view.disp, sel.t0)) < 3) app.sel = null;
      selChanged();
      app.invalidate();
      return;
    }
    if (g.kind.startsWith('nav')) {
      app.navActive = false;
      if (g.strip && e.pointerType === 'mouse') hover(p);
      g = null;
      app.invalidate();
      return;
    }
    if (g.kind === 'pan' && !cancelled) {
      // Fling: velocity over the last ~100 ms.
      const now = e.timeStamp;
      while (samples.length > 2 && now - samples[0].t > 100) samples.shift();
      const a = samples[0], b = samples[samples.length - 1];
      const idle = now - b.t;
      if (a && b && b.t > a.t && idle < 60) {
        const pxPerMs = (b.x - a.x) / (b.t - a.t);
        app.view.fling(-(pxPerMs / L.plot.w) * app.view.disp.span);
      }
      g = null;
      app.invalidate();
      return;
    }
    if (g.kind === 'press' && !cancelled) {
      const hit = g.hit;
      const type = g.type;
      g = null;
      if (hit.region === 'gutter' && hit.row >= 0) { app.solo(hit.row); return; }
      if (type === 'mouse' && hit.region === 'plot' && app.sel) { clearSel(); return; }
      if (type === 'mouse' && hit.region === 'plot' && app.pred && app.pred.unpin()) return;   // a click elsewhere unpins
      if (hit.region === 'lane') {
        if (isPredRow(hit.id) && app.pred) {
          app.pred.clickLane(hitPrediction(L, app.view.disp, app.pscene, p.x, p.y));
          return;
        }
        if (hit.id === 'model' && app.model) {
          const w = hitModelWindow(L, app.view.disp, { model: app.model, offset: app.st.mo || 0, duration: app.rec.duration_s }, p.x);
          if (w) app.runWindow(w);
          return;
        }
        const a = hitAnnotation(L, app.view.disp, app.ann, p.x, p.y);
        if (a) { app.frameItem(a.item); app.sections.highlightAnnotation(a.item); return; }
      }
      if (type !== 'mouse' && (hit.region === 'plot' || hit.region === 'lane' || hit.region === 'ruler')) {
        const t = tOf(L, app.view.disp, p.x);
        const now = e.timeStamp;
        if (lastTap && now - lastTap.t < 320 && Math.hypot(p.x - lastTap.x, p.y - lastTap.y) < 30) {
          zoomAt(p.x, 0.5);
          lastTap = null;
          return;
        }
        lastTap = { t: now, x: p.x, y: p.y };
        app.cursor = { kind: 'touch', t, x: null, y: p.y };
        app.invalidate();
      }
    }
    g = null;
  }
  canvas.addEventListener('pointerup', (e) => end(e));
  canvas.addEventListener('pointercancel', (e) => end(e, true));
  canvas.addEventListener('pointerleave', (e) => {
    if (e.pointerType === 'mouse' && !g) {
      app.cursor = { kind: null, x: null, y: null, t: null };
      app.hover = { row: -1, ann: null };
      app.trendHover = null;
      app.invalidate();
    }
  });

  function zoomAt(x, factor) {
    const L = app.L, v = app.view.tween ? app.view.tween.to : app.view.target;
    const fx = clamp((x - L.plot.x0) / L.plot.w, 0, 1);
    app.view.zoomAbout(v.t0 + fx * v.span, fx, factor, 'tween', { ms: 320 });
    app.invalidate();
  }

  canvas.addEventListener('dblclick', (e) => {
    if (!ready()) return;
    const p = local(e);
    const hit = hitRegion(app.L, p.x, p.y);
    if (hit.region === 'plot' || hit.region === 'ruler') zoomAt(p.x, e.shiftKey ? 2 : 0.5);
  });

  canvas.addEventListener('wheel', (e) => {
    if (!ready()) return;
    e.preventDefault();
    const L = app.L;
    const p = local(e);
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? L.plot.w : 1;
    const dx = e.deltaX * unit, dy = e.deltaY * unit;
    const v = app.view.target;
    // Over the trend strip or the navigator the wheel still works the traces, zooming about the page's centre.
    const below = p.y >= L.foot.y0;
    if (e.ctrlKey || e.metaKey) {
      // Trackpad pinch arrives as ctrl+wheel with small deltas; a mouse wheel with ctrl has large ones.
      const factor = Math.exp(clamp(dy, -60, 60) * 0.01);
      // The time under the pointer as displayed stays put: both the displayed and the target view
      // put it at fraction fx, and easing interpolates them linearly, so it holds throughout.
      const fx = below ? 0.5 : clamp((p.x - L.plot.x0) / L.plot.w, 0, 1);
      const tA = below ? app.view.disp.t0 + app.view.disp.span / 2 : tOf(L, app.view.disp, p.x);
      const span = clamp(v.span * factor, app.view.minSpan, app.rec.duration_s);
      app.view.set(tA - fx * span, span, 'ease');
    } else {
      const d = Math.abs(dx) > Math.abs(dy) ? dx : dy;
      app.view.panBy((d / L.plot.w) * v.span, 'ease');
    }
    if (e.pointerType !== 'touch') setCursorMouse(p);
    app.invalidate();
  }, { passive: false });

  // Safari trackpad pinch (gesture events) - prevent page zoom; wheel+ctrl covers other browsers.
  for (const type of ['gesturestart', 'gesturechange', 'gestureend']) {
    canvas.addEventListener(type, (e) => e.preventDefault());
  }

  // Keyboard.
  window.addEventListener('keydown', (e) => {
    const tag = (e.target && e.target.tagName) || '';
    if (/^(INPUT|SELECT|TEXTAREA)$/.test(tag) || (e.target && e.target.isContentEditable)) return;
    if (e.key === 'Escape') {
      const open = app.ui.sheet.isOpen || app.ui.popover.isOpen;
      app.ui.sheet.close(); app.ui.popover.close();
      // Unpin a model window first; a second Esc clears the selection. It never stops a job.
      if (!open && !(app.pred && app.pred.unpin())) clearSel();
      return;
    }
    if (!app.rec || e.altKey || e.ctrlKey || e.metaKey) return;
    const k = e.key;
    let handled = true;
    if (k === 'ArrowRight') app.page(1);
    else if (k === 'ArrowLeft') app.page(-1);
    else if (k === 'ArrowUp') app.stepSens(-1);
    else if (k === 'ArrowDown') app.stepSens(1);
    else if (k === '+' || k === '=') app.zoomCentre(0.5);
    else if (k === '-' || k === '_') app.zoomCentre(2);
    else if (k === 'f' || k === 'F') app.fit();
    else if (k === '1') app.setSpan(10);
    else if (k === '2') app.setSpan(30);
    else if (k === '3') app.setSpan(60);
    else if (k === '4') app.setSpan(300);
    else if (k === ']') app.stepAnnotation(1);
    else if (k === '[') app.stepAnnotation(-1);
    else if (k === '?') app.showShortcuts();
    else if (k === '.' && app.pred) app.pred.step(1);
    else if (k === ',' && app.pred) app.pred.step(-1);
    else if ((k === 'r' || k === 'R') && app.pred) app.pred.run('view');
    else handled = false;
    if (handled) e.preventDefault();
  });
}
