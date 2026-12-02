// The encoders' WebAssembly runtime, off the main thread. It downloads a bundle in parts (HTTP range requests) into
// Cache Storage, so a download resumes after a reload and a downloaded bundle loads from this browser; checks its
// SHA-256 while streaming it into the runtime; conditions a span of the recording the model's own way (notch, band
// pass, 200 Hz, 100 µV units: the runtime's preprocess()) and posts each window's pooled embedding as it is read.
// Heads are applied on the main thread (predict.js), so one pass serves every head that shares its windows.
//
// In:  {type: 'caps'}
//      {type: 'probe', bundles: [{key, url, sha256, bytes}]}
//      {type: 'load', bundle: {key, url, sha256, bytes, dot7}, runtime: base URL of /runtime/}
//      {type: 'abort'}                                     stop a download (the parts read so far are kept)
//      {type: 'remove', bundle}                            delete a bundle from this browser
//      {type: 'span', id, x: Float32Array C*N, C, N, fs, notch, ids: Int32Array C, T, offsets: [sample at 200 Hz]}
//      {type: 'cancel', id}                                stop a span after the window in hand
// Out: {type: 'caps', ...}, {type: 'cached', items: {key: {done, got}}}, {type: 'progress', got, total, phase},
//      {type: 'ready', build, threads, d, format, ...}, {type: 'window', id, i, pooled, ms},
//      {type: 'span-done', id, prepMs, cancelled}, {type: 'error', where, id?, message}

const CACHE = 'peegui-models-v1';
const PART = 8 << 20;   // bytes per range request and per cached part

// smallest module using a v128 instruction: WebAssembly.validate tells whether SIMD is supported
const SIMD_PROBE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0,
  65, 0, 253, 15, 253, 98, 11]);
// the same with f32x4.relaxed_madd: relaxed SIMD (fused multiply-add)
const RELAXED_PROBE = (() => {
  const z = new Array(16).fill(0);
  const body = [0, ...[0, 1, 2].flatMap(() => [0xfd, 0x0c, ...z]), 0xfd, 0x85, 0x02, 0x0b];
  return new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, body.length + 2, 1,
    body.length, ...body]);
})();

let wasm = null, build = '', enc = null, encKey = '', abortCtl = null, info = null, fallback = '';
const cancelled = new Set();
let doing = 'idle';   // what the worker is doing (in the caps reply, for debugging)

// A stand-in for Worker inside this worker: the page creates the real one and passes messages both ways.
const relays = new Map();
let relaySeq = 0;
class RelayWorker extends EventTarget {
  constructor(url, opts = {}) {
    super();
    this.id = ++relaySeq;
    relays.set(this.id, this);
    postMessage({ type: 'spawn', id: this.id, url: String(url), opts: { type: opts.type, name: opts.name } });
  }
  postMessage(data) { postMessage({ type: 'relay', id: this.id, data }); }
  terminate() { postMessage({ type: 'kill', id: this.id }); relays.delete(this.id); }
}
function relayed(m) {
  const w = relays.get(m.id);
  if (!w) return;
  if (m.kind === 'message') w.dispatchEvent(new MessageEvent('message', { data: m.data }));
  else { const ev = new Event('error'); ev.message = m.message || 'the thread did not start'; w.dispatchEvent(ev); }
}

function caps() {
  const hasWasm = typeof WebAssembly === 'object';
  const simd = hasWasm && WebAssembly.validate(SIMD_PROBE);
  const relaxed = simd && WebAssembly.validate(RELAXED_PROBE);
  const coi = self.crossOriginIsolated === true && typeof SharedArrayBuffer === 'function';
  return { doing, wasm: hasWasm, simd, relaxed, coi, threads: coi && simd, cache: typeof caches !== 'undefined', cores: navigator.hardwareConcurrency || 4 };
}

// Parts are kept by the file's SHA-256, not its URL, so a newer pinned commit of the same file is not fetched again.
const partKey = (b, i) => `https://cache.peegui.invalid/sha256/${b.sha256}/part/${i}`;
const doneKey = (b) => `https://cache.peegui.invalid/sha256/${b.sha256}/done`;
const nParts = (b) => Math.ceil(b.bytes / PART);

async function openCache() { try { return await caches.open(CACHE); } catch { return null; } }

async function probe(bundles) {
  const items = {};
  const c = await openCache();
  for (const b of bundles) {
    let done = false, got = 0;
    if (c) {
      done = !!(await c.match(doneKey(b)));
      if (done) got = b.bytes;
      else for (let i = 0; i < nParts(b); i++) { if (await c.match(partKey(b, i))) got += Math.min(PART, b.bytes - i * PART); else break; }
    }
    items[b.key] = { done, got };
  }
  postMessage({ type: 'cached', items });
}

async function remove(b) {
  const c = await openCache();
  if (c) for (const r of await c.keys()) if (r.url.split('?')[0] === b.url) await c.delete(r);
  if (encKey === b.key && enc) { enc.free(); enc = null; encKey = ''; }
  await probe([b]);
}

async function loadRuntime(base) {
  if (wasm) return;
  const cp = caps();
  if (!cp.wasm) throw new Error('this browser lacks WebAssembly');
  let dir = cp.threads ? (cp.relaxed ? 'mt-relaxed' : 'mt') : cp.simd ? (cp.relaxed ? 'relaxed' : 'simd') : 'base';
  const load = async (d) => {
    const m = await import(new URL(`${d}/eegfm_wasm.js`, base).href);
    await m.default({ module_or_path: new URL(`${d}/eegfm_wasm_bg.wasm`, base) });
    return m;
  };
  try {
    wasm = await load(dir);
  } catch (e) {  // a relaxed build the engine refused after all: the plain one
    if (!dir.includes('relaxed')) throw e;
    fallback = `${dir}: ${e && e.message}`;
    dir = dir === 'mt-relaxed' ? 'mt' : 'simd';
    wasm = await load(dir);
  }
  if (dir.startsWith('mt')) {
    // pool threads; this worker computes too (8 in all is the knee on an 8-performance-core laptop)
    const n = Math.max(1, Math.min(7, (navigator.hardwareConcurrency || 4) - 1));
    // The pool's workers are started by the page for this worker (RelayWorker): some browsers refuse a worker
    // started from inside a worker. They then share this worker's memory and need nothing more from the page.
    const W = self.Worker;
    self.Worker = RelayWorker;
    try { await wasm.initThreadPool(n); } catch (e) {
      fallback = `threads: ${e && (e.message || e.type || e)}`;
      dir = dir === 'mt-relaxed' ? 'relaxed' : 'simd';
      wasm = await load(dir);
    } finally { if (W) self.Worker = W; }
  }
  build = dir;
}

/** Push the bundle into the runtime's loader part by part, from this browser's cache or the network. */
async function stream(b, loader) {
  const c = await openCache();
  const n = nParts(b);
  let got = 0, fromNet = false, lastPost = 0;
  abortCtl = new AbortController();
  for (let i = 0; i < n; i++) {
    const a = i * PART, z = Math.min(b.bytes, a + PART) - 1;
    let buf = null;
    const hit = c ? await c.match(partKey(b, i)) : null;
    if (hit) buf = new Uint8Array(await hit.arrayBuffer());
    if (!buf || buf.byteLength !== z - a + 1) {
      fromNet = true;
      const res = await fetch(b.url, { headers: { Range: `bytes=${a}-${z}` }, signal: abortCtl.signal });
      if (res.status === 200 && i === 0) {   // no range support: one stream, not resumable
        return streamWhole(b, loader, res);
      }
      if (res.status !== 206) throw Object.assign(new Error(`HTTP ${res.status}`), { where: 'download' });
      buf = await readAll(res, (k) => post(got + k));
      if (buf.byteLength !== z - a + 1) throw Object.assign(new Error('the connection closed early'), { where: 'download' });
      if (c) { try { await c.put(partKey(b, i), new Response(buf, { headers: { 'content-type': 'application/octet-stream' } })); } catch { /* quota: go on without */ } }
    }
    loader.push(buf);
    got += buf.byteLength;
    post(got, true);
  }
  abortCtl = null;
  return { cached: !fromNet, cache: c };
  function post(x, force = false) {
    const now = performance.now();
    if (force || now - lastPost > 80) { postMessage({ type: 'progress', got: x, total: b.bytes, phase: fromNet ? 'download' : 'cache' }); lastPost = now; }
  }
}

async function readAll(res, onBytes) {
  const reader = res.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); n += value.byteLength;
    onBytes(n);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const ch of chunks) { out.set(ch, o); o += ch.byteLength; }
  return out;
}

async function streamWhole(b, loader, res) {
  const reader = res.body.getReader();
  let n = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    loader.push(value); n += value.byteLength;
    const now = performance.now();
    if (now - last > 80) { postMessage({ type: 'progress', got: n, total: b.bytes, phase: 'download' }); last = now; }
  }
  abortCtl = null;
  return { cached: false, cache: null, whole: true };
}

async function load(m) {
  const t0 = performance.now();
  const b = m.bundle;
  await loadRuntime(m.runtime);
  if (enc && encKey === b.key) { postMessage({ type: 'ready', ...info, cached: true, loadMs: 0 }); return; }
  if (enc) { enc.free(); enc = null; encKey = ''; }
  const loader = new wasm.Loader();
  let got;
  try {
    got = await stream(b, loader);
  } catch (e) {
    loader.free();
    if (e && e.name === 'AbortError') throw Object.assign(new Error('cancelled'), { where: 'download', aborted: true });
    if (!e.where) e.where = 'download';
    throw e;
  }
  postMessage({ type: 'progress', got: b.bytes, total: b.bytes, phase: 'verify' });
  const sha = loader.sha256();
  if (sha !== b.sha256) {
    loader.free();
    const c = got.cache || await openCache();
    if (c) for (const r of await c.keys()) if (r.url.split('?')[0] === b.url) await c.delete(r);
    throw Object.assign(new Error('checksum differs'), { where: 'checksum' });
  }
  if (got.cache) { try { await got.cache.put(doneKey(b), new Response(JSON.stringify({ bytes: b.bytes, sha256: b.sha256 }))); } catch { /* ignore */ } }
  postMessage({ type: 'progress', got: b.bytes, total: b.bytes, phase: 'load' });
  enc = loader.finish();
  encKey = b.key;
  const { tile, int16 } = tuneKernels(enc.format);
  const dot7 = !!(b.dot7 && enc.format === 'i8' && wasm.relaxed && wasm.relaxed() && wasm.set_dot7);
  if (wasm.set_dot7) wasm.set_dot7(dot7);
  info = { build, threads: wasm.thread_count ? wasm.thread_count() : 1, d: enc.d_model, format: enc.format, arch: enc.arch,
    fallback, dot7, tile, int16, simd: wasm.simd ? wasm.simd() : false, relaxed: wasm.relaxed ? wasm.relaxed() : false };
  postMessage({ type: 'ready', ...info, cached: got.cached, loadMs: performance.now() - t0,
    memoryBytes: wasm.wasm_memory_bytes ? wasm.wasm_memory_bytes() : 0 });
}

// Kernels for this CPU, from a ~0.2 s micro-benchmark at load (the wasm engine cannot be told the target).
function tuneKernels(format) {
  if (!wasm.bench_gemm || !wasm.set_tile_rows || !(wasm.simd && wasm.simd())) return { tile: 0, int16: false };
  const time = (r, mode) => {
    let best = Infinity;
    for (let rep = 0; rep < 3; rep++) {
      const t = performance.now();
      wasm.bench_gemm(r, 96, 768, 768, 2, mode);
      if (rep) best = Math.min(best, performance.now() - t);
    }
    return best;
  };
  const tiles = [2, 3, 4].map((r) => ({ r, ms: time(r, format === 'i8' ? 1 : 0) })).sort((a, b) => a.ms - b.ms);
  const tile = tiles[0].r;
  let int16 = false;
  if (format === 'i8' && wasm.set_int8_path) int16 = time(tile, 2) < 0.9 * tiles[0].ms;
  wasm.set_tile_rows(tile);
  if (wasm.set_int8_path) wasm.set_int8_path(int16);
  return { tile, int16 };
}

const tick = () => new Promise((r) => setTimeout(r, 0));   // let 'cancel' messages in between windows

async function span(m) {
  if (!enc) throw Object.assign(new Error('the model is not loaded'), { where: 'run' });
  const t = performance.now();
  const C = m.C;
  doing = `preprocess ${m.id} ${C}x${m.N}`;
  const y = wasm.preprocess(m.x, C, m.N, m.fs, m.notch || undefined);
  const N2 = Math.floor(y.length / C);
  const prepMs = performance.now() - t;
  const d = enc.d_model;
  const x = new Float32Array(C * m.T);
  for (let i = 0; i < m.offsets.length; i++) {
    await tick();
    if (cancelled.has(m.id)) { cancelled.delete(m.id); postMessage({ type: 'span-done', id: m.id, prepMs, cancelled: true }); return; }
    const o = Math.max(0, Math.min(N2 - m.T, m.offsets[i]));
    for (let c = 0; c < C; c++) x.set(y.subarray(c * N2 + o, c * N2 + o + m.T), c * m.T);
    const t1 = performance.now();
    doing = `embed ${m.id} ${i}`;
    const out = enc.embed(x, m.ids, m.T);
    const pooled = out.slice(C * d, (C + 1) * d);
    postMessage({ type: 'window', id: m.id, i, pooled, ms: performance.now() - t1 }, [pooled.buffer]);
  }
  cancelled.delete(m.id);
  doing = 'idle';
  postMessage({ type: 'span-done', id: m.id, prepMs, cancelled: false });
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'relayed') relayed(m);
    else if (m.type === 'caps') postMessage({ type: 'caps', ...caps() });
    else if (m.type === 'probe') await probe(m.bundles);
    else if (m.type === 'load') await load(m);
    else if (m.type === 'abort') { if (abortCtl) abortCtl.abort(); }
    else if (m.type === 'remove') await remove(m.bundle);
    else if (m.type === 'span') { doing = `span ${m.id} received`; await span(m); }
    else if (m.type === 'cancel') cancelled.add(m.id);
  } catch (err) {
    const msg = String(err && err.message ? err.message : err);
    const oom = /memory|allocation|out of bounds/i.test(msg) && m.type === 'span';
    postMessage({ type: 'error', where: (err && err.where) || (m.type === 'span' ? 'run' : m.type === 'load' ? 'download' : m.type),
      id: m.id, aborted: !!(err && err.aborted), oom, message: msg });
  }
};
