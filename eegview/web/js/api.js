// Data-service client and the binary tile parser (see API.md).

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

/**
 * Parse a tile reply body.
 *   uint32 LE n, n bytes JSON header, zero padding to a multiple of 4, float32 LE data.
 * Returns {header, data: Float32Array, minmax, channels, bins}.
 * Data layout: level 0 [channels, bins]; level > 0 [channels, bins, 2] (min, max).
 */
export function parseTile(buffer) {
  if (!(buffer instanceof ArrayBuffer)) {
    // Node Buffer / typed array view: copy out the exact bytes.
    const v = buffer;
    buffer = v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength);
  }
  if (buffer.byteLength < 4) throw new Error('tile reply too short');
  const dv = new DataView(buffer);
  const n = dv.getUint32(0, true);
  if (4 + n > buffer.byteLength) throw new Error('tile header length past the end of the reply');
  const json = new TextDecoder().decode(new Uint8Array(buffer, 4, n));
  const header = JSON.parse(json);
  const start = Math.ceil((4 + n) / 4) * 4;
  const channels = header.channels | 0, bins = header.bins | 0;
  const minmax = !!header.minmax;
  const count = channels * bins * (minmax ? 2 : 1);
  const bytes = count * 4;
  if (start + bytes > buffer.byteLength) {
    throw new Error(`tile data is ${buffer.byteLength - start} bytes, expected ${bytes}`);
  }
  // `start` is a multiple of 4, so a direct view is aligned. Little-endian hosts only (all browsers in practice).
  let data;
  if (littleEndianHost) data = new Float32Array(buffer, start, count);
  else {
    data = new Float32Array(count);
    for (let i = 0; i < count; i++) data[i] = dv.getFloat32(start + 4 * i, true);
  }
  return {
    header, data, minmax, channels, bins,
    level: header.level, index: header.index,
    t0: header.t0, dt: header.dt,
    validBins: header.valid_bins ?? bins,
  };
}

/**
 * Parse a /api/samples reply: the same framing as a tile, with the header {names, units, fs, t0, n, channels,
 * duration_s} and float32 [channels, n] as-recorded samples. Returns {header, data}.
 */
export function parseSamples(buffer) {
  if (!(buffer instanceof ArrayBuffer)) { const v = buffer; buffer = v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength); }
  if (buffer.byteLength < 4) throw new Error('samples reply too short');
  const dv = new DataView(buffer);
  const n = dv.getUint32(0, true);
  if (4 + n > buffer.byteLength) throw new Error('samples header length past the end of the reply');
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n)));
  const start = Math.ceil((4 + n) / 4) * 4;
  const count = (header.channels | 0) * (header.n | 0);
  if (start + count * 4 > buffer.byteLength) throw new Error('samples reply is shorter than its header says');
  let data;
  if (littleEndianHost) data = new Float32Array(buffer, start, count);
  else { data = new Float32Array(count); for (let i = 0; i < count; i++) data[i] = dv.getFloat32(start + 4 * i, true); }
  return { header, data };
}

const littleEndianHost = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;

/** Query string from an object, skipping null/undefined. */
export function qs(params) {
  const parts = [];
  for (const [k, v] of Object.entries(params)) {
    if (v === null || v === undefined) continue;
    parts.push(encodeURIComponent(k) + '=' + encodeURIComponent(v));
  }
  return parts.join('&');
}

async function errorFrom(res) {
  let msg = `${res.status} ${res.statusText}`.trim();
  try {
    const text = await res.text();
    try { const j = JSON.parse(text); if (j && j.error) msg = j.error; } catch { if (text) msg = text.slice(0, 400); }
  } catch { /* ignore */ }
  return new ApiError(res.status, msg);
}

export function createApi(base = '', fetchImpl = (...a) => fetch(...a)) {
  async function getJson(path, params, signal) {
    let res;
    try {
      res = await fetchImpl(`${base}${path}${params ? '?' + qs(params) : ''}`, { signal });
    } catch (e) {
      if (e.name === 'AbortError') throw e;
      throw new ApiError(0, 'The viewer service is not reachable. Is the peegui server still running?');
    }
    if (!res.ok) throw await errorFrom(res);
    return res.json();
  }
  return {
    datasets: (signal) => getJson('/api/datasets', null, signal),
    recordings: (ds, q, offset, limit, signal, refresh = false) =>
      getJson('/api/recordings', { ds, q: q || null, offset, limit, refresh: refresh ? 1 : null }, signal),
    recording: (ds, rec, signal) => getJson('/api/recording', { ds, rec }, signal),
    annotations: (ds, rec, signal) => getJson('/api/annotations', { ds, rec }, signal),
    models: (signal) => getJson('/api/models', null, signal),
    modelRun: (ds, rec, model, t0, signal) => getJson('/api/model/run', { ds, rec, model, t0 }, signal),
    measures: (ds, rec, t0, t1, signal) => getJson('/api/measures', { ds, rec, t0: +(+t0).toFixed(3), t1: +(+t1).toFixed(3) }, signal),
    trends: (ds, rec, epoch, e0, e1, signal) => getJson('/api/trends', { ds, rec, epoch, e0, e1 }, signal),
    async samples(p, signal) {
      let res;
      try {
        res = await fetchImpl(`${base}/api/samples?` + qs({ ds: p.ds, rec: p.rec, t0: +(+p.t0).toFixed(4), t1: +(+p.t1).toFixed(4), channels: p.channels.join(',') }), { signal });
      } catch (e) {
        if (e.name === 'AbortError') throw e;
        throw new ApiError(0, 'The viewer service is not reachable. Is the peegui server still running?');
      }
      if (!res.ok) throw await errorFrom(res);
      return parseSamples(await res.arrayBuffer());
    },
    async tile(p, signal) {
      let res;
      try {
        res = await fetchImpl(`${base}/api/tile?` + qs({
          ds: p.ds, rec: p.rec, montage: p.montage, hp: p.hp || 0, lp: p.lp || 0, notch: p.notch || 0,
          level: p.level, index: p.index,
        }), { signal });
      } catch (e) {
        if (e.name === 'AbortError') throw e;
        throw new ApiError(0, 'The viewer service is not reachable. Is the peegui server still running?');
      }
      if (!res.ok) throw await errorFrom(res);
      return parseTile(await res.arrayBuffer());
    },
  };
}
