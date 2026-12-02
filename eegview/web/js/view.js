// View state {t0, span}: a target and a displayed value that moves toward it on a clock.
// Three kinds of motion, all driven by timestamps (never frame counts):
//   ease    - exponential approach to the target (wheel, keyboard amplitude-free moves)
//   tween   - a timed eased transition (paging, jumps, presets, fit)
//   inertia - a velocity that decays after a drag is released
// No DOM access; `now` is passed in.

import { clamp, lerp, easeInOutCubic } from './util.js';

export const MIN_SPAN = 0.5;

export class View {
  constructor({ tau = 70, friction = 325 } = {}) {
    this.duration = 10;
    this.minSpan = MIN_SPAN;
    this.target = { t0: 0, span: 10 };
    this.disp = { t0: 0, span: 10 };
    this.tween = null;
    this.vel = 0;          // seconds per millisecond, for inertia
    this.tau = tau;
    this.friction = friction;
    this.last = null;
    this.dir = 0;          // last pan direction (-1, 0, 1)
  }

  setDuration(d) {
    this.duration = Math.max(d || 0, 1e-3);
    this.minSpan = Math.min(MIN_SPAN, this.duration);
    this.target = this.clamp(this.target);
    this.disp = this.clamp(this.disp);
  }

  clamp({ t0, span }) {
    span = clamp(span, this.minSpan, this.duration);
    t0 = clamp(t0, 0, Math.max(0, this.duration - span));
    return { t0, span };
  }

  get moving() {
    return !!this.tween || this.vel !== 0 ||
      Math.abs(this.disp.t0 - this.target.t0) > 1e-9 || Math.abs(this.disp.span - this.target.span) > 1e-9;
  }

  /**
   * Set the view. mode: 'none' (jump), 'ease' (approach), 'tween' (timed, `ms`).
   * anchor: {t, fx} keeps time t at fraction fx of the width during a tween.
   */
  set(t0, span, mode = 'ease', { ms = 380, anchor = null, now = null } = {}) {
    const next = this.clamp({ t0, span });
    const ref = mode === 'tween' ? this.disp : this.target;
    if (next.t0 !== ref.t0) this.dir = Math.sign(next.t0 - ref.t0);
    this.vel = 0;
    if (mode === 'none') {
      this.tween = null; this.target = next; this.disp = { ...next };
    } else if (mode === 'tween') {
      this.tween = { from: { ...this.disp }, to: next, start: now, ms, anchor };
      this.target = next;
    } else {
      this.tween = null; this.target = next;
    }
  }

  /** Zoom by `factor` (>1 zooms out) keeping time `t` at fraction `fx` of the width. */
  zoomAbout(t, fx, factor, mode = 'ease', opts = {}) {
    const base = mode === 'tween' ? this.disp : this.target;
    const span = clamp(base.span * factor, this.minSpan, this.duration);
    this.set(t - fx * span, span, mode, { ...opts, anchor: mode === 'tween' ? { t, fx } : null });
  }

  panBy(dt, mode = 'ease', opts = {}) {
    const base = mode === 'tween' && this.tween ? this.tween.to : this.target;
    this.set(base.t0 + dt, base.span, mode, opts);
  }

  /** Direct manipulation (drag): display follows exactly. */
  drag(t0) {
    this.tween = null; this.vel = 0;
    const next = this.clamp({ t0, span: this.disp.span });
    if (next.t0 !== this.disp.t0) this.dir = Math.sign(next.t0 - this.disp.t0);
    this.target = next; this.disp = { ...next };
  }

  /** Start inertia with velocity in seconds per millisecond. */
  fling(vel) {
    this.tween = null;
    this.target = { ...this.disp };
    const cap = (6 * this.disp.span) / 1000;   // at most ~6 spans per second (about 2 spans of travel)
    vel = clamp(vel, -cap, cap);
    this.vel = Math.abs(vel) * this.friction > this.disp.span * 0.002 ? vel : 0;
  }

  stop() {
    this.tween = null; this.vel = 0; this.target = { ...this.disp };
  }

  /** Advance to time `now` (ms). Returns true when the displayed view changed. */
  step(now) {
    const dt = this.last == null ? 16 : clamp(now - this.last, 0, 1000);
    this.last = now;
    const before = this.disp;
    if (this.tween) {
      const tw = this.tween;
      if (tw.start == null) tw.start = now;
      const f = clamp((now - tw.start) / tw.ms, 0, 1);
      const e = easeInOutCubic(f);
      const span = Math.exp(lerp(Math.log(tw.from.span), Math.log(tw.to.span), e));
      let t0;
      if (tw.anchor) t0 = tw.anchor.t - tw.anchor.fx * span;
      else {
        const c = lerp(tw.from.t0 + tw.from.span / 2, tw.to.t0 + tw.to.span / 2, e);
        t0 = c - span / 2;
      }
      this.disp = f >= 1 ? { ...tw.to } : this.clamp({ t0, span });
      if (f >= 1) this.tween = null;
    } else if (this.vel !== 0) {
      const t0 = this.disp.t0 + this.vel * dt;
      const next = this.clamp({ t0, span: this.disp.span });
      this.dir = Math.sign(this.vel);
      if (next.t0 !== t0) this.vel = 0;                         // hit an end
      else this.vel *= Math.exp(-dt / this.friction);
      if (Math.abs(this.vel) * this.friction < this.disp.span * 0.0005) this.vel = 0;
      this.disp = next; this.target = { ...next };
    } else {
      const a = 1 - Math.exp(-dt / this.tau);
      let t0 = lerp(this.disp.t0, this.target.t0, a);
      let span = lerp(this.disp.span, this.target.span, a);
      const eps = this.target.span * 2e-5;
      if (Math.abs(t0 - this.target.t0) < eps && Math.abs(span - this.target.span) < eps) {
        t0 = this.target.t0; span = this.target.span;
      }
      this.disp = { t0, span };
    }
    return before.t0 !== this.disp.t0 || before.span !== this.disp.span;
  }
}
