// Test-only helpers: build tile reply bytes exactly as API.md describes, and a tiny mock fetch.

export function makeTileBytes(header, values, { padByte = 0 } = {}) {
  const json = new TextEncoder().encode(JSON.stringify(header));
  const start = Math.ceil((4 + json.length) / 4) * 4;
  const buf = new ArrayBuffer(start + values.length * 4);
  const dv = new DataView(buf);
  dv.setUint32(0, json.length, true);
  new Uint8Array(buf, 4, json.length).set(json);
  for (let i = 4 + json.length; i < start; i++) dv.setUint8(i, padByte);
  values.forEach((v, i) => dv.setFloat32(start + 4 * i, v, true));
  return buf;
}

/** A synthetic tile: channel c, bin i -> c * 100 + i (min-max: (v - 1, v + 1)). */
export function syntheticTile({ level = 0, index = 0, bins = 8, channels = 2, fs = 256, valid = bins }) {
  const minmax = level > 0;
  const dt = Math.pow(2, level) / fs;
  const vals = [];
  for (let c = 0; c < channels; c++) for (let i = 0; i < bins; i++) {
    const v = i < valid ? c * 100 + i : NaN;
    if (minmax) vals.push(v - 1, v + 1); else vals.push(v);
  }
  const header = { level, index, t0: index * bins * dt, dt, bins, channels, minmax, valid_bins: valid };
  return makeTileBytes(header, vals);
}

/** Mock fetch for createApi: routes -> handler(params) returning {status, json} or {status, body}. */
export function mockFetch(routes, log = []) {
  return async (url, opts = {}) => {
    const u = new URL(url, 'http://x');
    const params = Object.fromEntries(u.searchParams.entries());
    log.push({ path: u.pathname, params });
    if (opts.signal && opts.signal.aborted) { const e = new Error('aborted'); e.name = 'AbortError'; throw e; }
    const r = routes[u.pathname] ? await routes[u.pathname](params) : { status: 404, json: { error: 'no route' } };
    const status = r.status || 200;
    return {
      ok: status < 400, status, statusText: '',
      json: async () => r.json,
      text: async () => JSON.stringify(r.json),
      arrayBuffer: async () => r.body,
    };
  };
}
