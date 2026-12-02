// Main-thread client of the prediction worker (predict-worker.js): downloads, the heads, and a queue of spans
// with two priorities (the view first, then a whole-recording job), one span in flight. A span is up to
// SPAN_WINDOWS windows of one pass: its raw samples (with a conditioning margin) come from /api/samples, the worker
// conditions them once and posts each window's embedding, which goes into the PredictSet as it arrives.
//
// Events (onEvent(type, payload)): 'progress' {got, total, phase}, 'ready' {...info}, 'window' {set, pass, start,
// ms}, 'speed' {ms}, 'done' {kind, n, elapsed}, 'error' {where, message, oom, aborted}, 'state' {}.

import { SPAN_WINDOWS, MARGIN_S, channelPlan, readList, assemble, parseHead, headUrl, chunkStarts, nearestFirst, centreOut } from './predict.js';

const HEAD_CACHE = 'peegui-models-v1';
const SPEED_N = 8;

async function sha256Hex(buf) {
  const d = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, '0')).join('');
}

export class PredictEngine {
  /**
   * samples(p, signal) -> Promise<{header, data: Float32Array}> for p = {ds, rec, t0, t1, channels};
   * runtimeBase: absolute URL of /runtime/; onEvent(type, payload).
   */
  constructor({ samples, runtimeBase, onEvent = () => {}, workerUrl = new URL('./predict-worker.js', import.meta.url) }) {
    this.samples = samples;
    this.runtimeBase = runtimeBase;
    this.onEvent = onEvent;
    this.workerUrl = workerUrl;
    this.worker = null;
    this.waiters = new Map();      // reply type -> [resolve, reject]
    this.loaded = '';              // bundle key ready in the worker
    this.loading = null;           // {bundle, promise}
    this.info = null;
    this.headCache = new Map();    // url -> Promise<parsed>
    this.viewQ = []; this.jobQ = [];
    this.inFlight = null;          // {span, id, ctl}
    this.seq = 0;
    this.speeds = [];
    this.runs = { view: null, job: null };
  }

  ensureWorker() {
    if (this.worker) return this.worker;
    const w = new Worker(this.workerUrl, { type: 'module', name: 'peegui-predict' });
    w.onmessage = (e) => this.onMessage(e.data);
    w.onerror = (e) => {
      const err = { where: this.loading ? 'download' : 'run', message: e.message || 'the model worker failed' };
      this.fail(err);
    };
    this.worker = w;
    return w;
  }

  ask(msg, reply) {
    const w = this.ensureWorker();
    return new Promise((resolve, reject) => {
      this.waiters.set(reply, [resolve, reject]);
      w.postMessage(msg);
    });
  }

  onMessage(m) {
    if (m.type === 'spawn' || m.type === 'relay' || m.type === 'kill') { this.relay(m); return; }
    if (m.type === 'progress') { this.onEvent('progress', m); return; }
    if (m.type === 'window') { this.onWindow(m); return; }
    if (m.type === 'span-done') { this.onSpanDone(m); return; }
    if (m.type === 'error') {
      if (m.where === 'run' || (this.inFlight && m.id === this.inFlight.id)) { this.onSpanError(m); return; }
      const reply = m.where === 'checksum' || m.where === 'download' ? 'ready' : m.where === 'probe' || m.where === 'remove' ? 'cached' : m.where;
      const w = this.waiters.get(reply);
      if (w) { this.waiters.delete(reply); w[1](Object.assign(new Error(m.message), m)); }
      return;
    }
    const w = this.waiters.get(m.type);
    if (w) { this.waiters.delete(m.type); w[0](m); }
  }

  /** Start (and talk to) the runtime's thread-pool workers on the worker's behalf. */
  relay(m) {
    if (!this.pool) this.pool = new Map();
    if (m.type === 'spawn') {
      const w = new Worker(new URL(m.url, location.href), m.opts);
      w.addEventListener('message', (e) => this.worker.postMessage({ type: 'relayed', id: m.id, kind: 'message', data: e.data }));
      w.addEventListener('error', (e) => this.worker.postMessage({ type: 'relayed', id: m.id, kind: 'error', message: e.message || '' }));
      this.pool.set(m.id, w);
    } else if (m.type === 'relay') { const w = this.pool.get(m.id); if (w) w.postMessage(m.data); }
    else if (m.type === 'kill') { const w = this.pool.get(m.id); if (w) w.terminate(); this.pool.delete(m.id); }
  }

  fail(err) {
    for (const [, w] of this.waiters) w[1](Object.assign(new Error(err.message), err));
    this.waiters.clear();
    if (this.inFlight) this.onSpanError({ ...err, id: this.inFlight.id });
  }

  // -- the model files

  /** {wasm, simd, relaxed, coi, threads, cache, cores} as the worker sees them. */
  caps() { return this.ask({ type: 'caps' }, 'caps'); }

  /** {key: {done, got}} for bundles [{key, url, sha256, bytes}]. */
  async probe(bundles) { return (await this.ask({ type: 'probe', bundles }, 'cached')).items; }

  /** Download (or read from this browser) and load a bundle. Resolves with the worker's ready info. */
  load(bundle) {
    if (this.loaded === bundle.key && this.info) return Promise.resolve(this.info);
    if (this.loading && this.loading.bundle.key === bundle.key) return this.loading.promise;
    const promise = this.ask({ type: 'load', bundle, runtime: this.runtimeBase }, 'ready').then((info) => {
      this.loading = null; this.loaded = bundle.key; this.info = info;
      this.onEvent('ready', info);
      this.pump();
      return info;
    }, (e) => { this.loading = null; throw e; });
    this.loading = { bundle, promise };
    return promise;
  }

  abortDownload() { if (this.worker) this.worker.postMessage({ type: 'abort' }); }

  async remove(bundle) {
    if (this.loaded === bundle.key) { this.loaded = ''; this.info = null; }
    return (await this.ask({ type: 'remove', bundle }, 'cached')).items;
  }

  /** The parsed heads (Map id -> parsed) of an encoder, fetched from the pinned URLs and checked. */
  async heads(enc, ids) {
    const out = new Map();
    await Promise.all(ids.map(async (id) => out.set(id, await this.head(enc, id))));
    return out;
  }

  head(enc, id) {
    const url = headUrl(enc, id);
    if (!this.headCache.has(url)) {
      const p = this.fetchHead(enc, id, url);
      this.headCache.set(url, p);
      p.catch(() => this.headCache.delete(url));
    }
    return this.headCache.get(url);
  }

  async fetchHead(enc, id, url) {
    const want = enc.heads.files[id];
    let cache = null;
    try { cache = await caches.open(HEAD_CACHE); } catch { cache = null; }
    let buf = null;
    const hit = cache ? await cache.match(url) : null;
    if (hit) buf = await hit.arrayBuffer();
    if (!buf || (want && (await sha256Hex(buf)) !== want[1])) {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      buf = await res.arrayBuffer();
      if (want && (await sha256Hex(buf)) !== want[1]) throw new Error('the head file does not match the published file');
      if (cache) { try { await cache.put(url, new Response(buf.slice(0), { headers: { 'content-type': 'application/json' } })); } catch { /* ignore */ } }
    }
    return parseHead(JSON.parse(new TextDecoder().decode(buf)), { id }, enc.d);
  }

  // -- running

  /** Median ms of the last windows read here, or null. */
  get speed() {
    if (!this.speeds.length) return null;
    const s = this.speeds.slice().sort((a, b) => a - b);
    return s[s.length >> 1];
  }

  get busy() { return !!this.inFlight || this.viewQ.length > 0 || this.jobQ.length > 0; }
  get jobBusy() { return !!this.runs.job && (this.jobQ.length > 0 || (this.inFlight && this.inFlight.span.kind === 'job')); }

  /**
   * Queue the windows of a run. ctx: {set, ds, rec, fs, duration, recChannels, notch}; plan: planRun() passes with
   * {key, T, window_s, hop, starts, heads}; kind 'view' (jumps the queue; replaces a pending view run) or 'job'.
   * headOf(id) gives the registry head (for its channels). force re-reads windows already read.
   */
  run(ctx, plan, kind, { headOf, force = false, centre = null } = {}) {
    const spans = [];
    let n = 0;
    for (const p of plan) {
      const starts = force ? p.starts : p.starts.filter((s) => !ctx.set.has(p.key, s));
      if (!starts.length) continue;
      const head = headOf(p.heads[0]);
      const rl = readList(ctx.recChannels, channelPlan(ctx.recChannels, head));
      ctx.set.want(p.key, p.window_s, p.starts, p.hop);
      const sorted = starts.slice().sort((a, b) => a - b);
      let chunks = chunkStarts(sorted, SPAN_WINDOWS);
      if (centre != null) chunks = nearestFirst(chunks, p.window_s, centre);
      for (const ch of chunks) {
        const order = centre != null && kind === 'view' ? centreOut(ch, p.window_s, centre) : ch;
        spans.push({ kind, ctx, pass: p, head, names: rl.names, sources: rl.sources, starts: order });
        n += ch.length;
      }
      if (kind === 'job') {
        let q = ctx.set.queued.get(p.key);
        if (!q) { q = new Set(); ctx.set.queued.set(p.key, q); }
        for (const s of starts) q.add(Math.round(s * 1000));
      }
    }
    const now = performance.now();
    if (kind === 'view') { this.viewQ = spans; this.runs.view = { n, done: 0, started: now, set: ctx.set }; }
    else { this.jobQ.push(...spans); const r = this.runs.job; this.runs.job = r && r.set === ctx.set ? { ...r, n: r.n + n } : { n, done: 0, started: now, set: ctx.set }; }
    if (!n) this.finish(kind);
    this.pump();
    this.onEvent('state', {});
    return n;
  }

  /** Stop the whole-recording job after the window in hand; everything read is kept. */
  stopJob() {
    for (const s of this.jobQ) { const q = s.ctx.set.queued.get(s.pass.key); if (q) q.clear(); }
    this.jobQ = [];
    if (this.inFlight && this.inFlight.span.kind === 'job') { this.inFlight.stopping = true; this.cancelInFlight(); }
    this.runs.job = null;
    this.onEvent('state', {});
  }

  /** Drop everything queued (another recording, another encoder). */
  clear() {
    this.viewQ = []; this.jobQ = [];
    for (const k of ['view', 'job']) this.runs[k] = null;
    if (this.inFlight) this.cancelInFlight();
    this.onEvent('state', {});
  }

  cancelInFlight() {
    const f = this.inFlight;
    if (!f) return;
    f.cancelled = true;
    if (f.ctl) f.ctl.abort();
    if (this.worker && f.posted) this.worker.postMessage({ type: 'cancel', id: f.id });
  }

  async pump() {
    if (this.inFlight || !this.loaded) return;
    const span = this.viewQ.shift() || this.jobQ.shift();
    if (!span) return;
    const id = ++this.seq;
    const f = { span, id, ctl: new AbortController(), posted: false, cancelled: false, i: 0 };
    this.inFlight = f;
    const { ctx, pass } = span;
    span.ctx.set.reading = { pass: pass.key, start: span.starts[0] };
    this.onEvent('state', {});
    try {
      const first = Math.min(...span.starts), last = Math.max(...span.starts);
      const t0 = Math.max(0, first - MARGIN_S), t1 = Math.min(ctx.duration, last + pass.window_s + MARGIN_S);
      const r = await this.samples({ ds: ctx.ds, rec: ctx.rec, t0, t1, channels: span.names }, f.ctl.signal);
      if (f.cancelled) { this.endSpan(f); return; }
      const N = r.header.n;
      const x = assemble(r.data, N, span.sources);
      const ids = Int32Array.from(span.head.ids);
      const offsets = span.starts.map((s) => Math.round((s - r.header.t0) * 200));
      f.posted = true;
      this.worker.postMessage({ type: 'span', id, x, C: span.sources.length, N, fs: r.header.fs, notch: ctx.notch, ids, T: pass.T, offsets }, [x.buffer]);
    } catch (e) {
      if (f.cancelled || (e && e.name === 'AbortError')) { this.endSpan(f); return; }
      this.onSpanError({ id, where: 'run', message: e.message || String(e) });
    }
  }

  onWindow(m) {
    const f = this.inFlight;
    if (!f || m.id !== f.id) return;
    const { span } = f;
    const start = span.starts[m.i];
    span.ctx.set.put(span.pass.key, span.pass.window_s, start, span.pass.hop, m.pooled, performance.now());
    span.ctx.set.reading = m.i + 1 < span.starts.length ? { pass: span.pass.key, start: span.starts[m.i + 1] } : null;
    this.speeds.push(m.ms);
    if (this.speeds.length > SPEED_N) this.speeds.shift();
    const run = this.runs[span.kind];
    if (run && run.set === span.ctx.set) run.done++;
    this.onEvent('window', { set: span.ctx.set, pass: span.pass.key, start, ms: m.ms });
    this.onEvent('speed', { ms: this.speed });
  }

  onSpanDone(m) {
    if (m.prepMs != null) { this.prep = this.prep || []; this.prep.push(m.prepMs); if (this.prep.length > 8) this.prep.shift(); }
    const f = this.inFlight;
    if (!f || m.id !== f.id) return;
    this.endSpan(f);
  }

  endSpan(f) {
    if (this.inFlight !== f) return;
    this.inFlight = null;
    f.span.ctx.set.reading = null;
    const kind = f.span.kind;
    const q = kind === 'view' ? this.viewQ : this.jobQ;
    if (!q.length && !f.stopping) this.finish(kind);
    this.onEvent('state', {});
    this.pump();
  }

  finish(kind) {
    const r = this.runs[kind];
    if (!r) return;
    this.runs[kind] = null;
    this.onEvent('done', { kind, n: r.done, total: r.n, elapsed: (performance.now() - r.started) / 1000, set: r.set });
  }

  onSpanError(m) {
    const f = this.inFlight;
    this.inFlight = null;
    if (f) { f.span.ctx.set.reading = null; f.span.ctx.set.failed = { pass: f.span.pass.key, start: f.span.starts[0] }; }
    for (const s of this.jobQ) { const q = s.ctx.set.queued.get(s.pass.key); if (q) q.clear(); }
    this.viewQ = []; this.jobQ = [];
    this.runs = { view: null, job: null };
    this.onEvent('error', { where: 'run', message: m.message, oom: !!m.oom });
    this.onEvent('state', {});
  }
}
