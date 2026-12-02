import test from 'node:test';
import assert from 'node:assert/strict';
import { parseTile, createApi, ApiError, qs } from '../../eegview/web/js/api.js';
import { makeTileBytes, syntheticTile, mockFetch } from './mock.mjs';

test('parseTile: level 0, header padding to a multiple of 4', () => {
  for (const extra of ['', 'x', 'xx', 'xxx']) {
    const header = { level: 0, index: 3, t0: 12, dt: 1 / 256, bins: 4, channels: 2, minmax: false, valid_bins: 4, pad: extra };
    const t = parseTile(makeTileBytes(header, [1, 2, 3, 4, 5, 6, 7, 8]));
    assert.equal(t.channels, 2);
    assert.equal(t.bins, 4);
    assert.equal(t.minmax, false);
    assert.deepEqual([...t.data], [1, 2, 3, 4, 5, 6, 7, 8]);
    assert.equal(t.t0, 12);
    assert.equal(t.index, 3);
  }
});

test('parseTile: min-max layout [channels, bins, 2] and NaN past the end', () => {
  const t = parseTile(syntheticTile({ level: 2, bins: 4, channels: 3, valid: 3 }));
  assert.equal(t.minmax, true);
  assert.equal(t.data.length, 3 * 4 * 2);
  // channel 2, bin 1 -> value 201 -> (200, 202)
  assert.equal(t.data[(2 * 4 + 1) * 2], 200);
  assert.equal(t.data[(2 * 4 + 1) * 2 + 1], 202);
  assert.ok(Number.isNaN(t.data[(0 * 4 + 3) * 2]));
  assert.equal(t.validBins, 3);
});

test('parseTile: accepts a Node Buffer view with an offset', () => {
  const ab = syntheticTile({ bins: 4, channels: 1 });
  const big = Buffer.alloc(ab.byteLength + 3);
  Buffer.from(ab).copy(big, 3);
  const t = parseTile(big.subarray(3));
  assert.deepEqual([...t.data], [0, 1, 2, 3]);
});

test('parseTile: rejects truncated bodies', () => {
  const ab = syntheticTile({ bins: 4, channels: 2 });
  assert.throws(() => parseTile(ab.slice(0, ab.byteLength - 4)), /expected/);
  assert.throws(() => parseTile(new ArrayBuffer(2)), /short/);
});

test('createApi: query strings and JSON errors become ApiError with the server message', async () => {
  const log = [];
  const api = createApi('', mockFetch({
    '/api/recordings': () => ({ json: { total: 0, offset: 0, items: [] } }),
    '/api/recording': () => ({ status: 503, json: { error: 'ssh connection to h is not open: run `ssh h` in a terminal' } }),
    '/api/tile': (p) => ({ body: syntheticTile({ level: +p.level, index: +p.index, bins: 8, channels: 2 }) }),
  }, log));
  await api.recordings('ds', 'a b', 0, 200);
  assert.deepEqual(log[0].params, { ds: 'ds', q: 'a b', offset: '0', limit: '200' });
  await api.recordings('ds', '', 0, 200);
  assert.equal(log[1].params.q, undefined);
  await assert.rejects(api.recording('ds', 'r'), (e) => e instanceof ApiError && e.status === 503 && e.message.startsWith('ssh connection'));
  const t = await api.tile({ ds: 'd', rec: 'r', montage: 'raw', hp: 0.5, lp: 70, notch: 0, level: 1, index: 2 });
  assert.equal(t.index, 2);
  assert.equal(log[3].params.notch, '0');
  assert.equal(qs({ a: 1, b: null, c: 'x/y' }), 'a=1&c=x%2Fy');
});

// Against the real service when it is running (EEGVIEW_URL=http://127.0.0.1:8774).
const live = process.env.EEGVIEW_URL;
test('live service: tile bytes parse and match the recording', { skip: !live && 'EEGVIEW_URL not set' }, async () => {
  const api = createApi(live, fetch);
  const ds = (await api.datasets()).datasets.find((d) => d.id === 'synthetic');
  assert.ok(ds, 'synthetic dataset listed');
  const recs = await api.recordings('synthetic', '', 0, 200);
  assert.ok(recs.total >= 1);
  const rec = await api.recording('synthetic', recs.items[0].id);
  for (const m of rec.montages.filter((x) => x.available)) {
    for (const level of [0, 1, rec.max_level]) {
      const t = await api.tile({ ds: 'synthetic', rec: rec.id, montage: m.id, hp: 0.5, lp: 70, notch: 0, level, index: 0 });
      assert.equal(t.level, level);
      assert.equal(t.channels, m.channels.length, `${m.id}: channels`);
      assert.equal(t.bins, rec.tile_bins);
      assert.equal(t.minmax, level > 0);
      assert.ok(Math.abs(t.dt - Math.pow(2, level) / rec.fs) < 1e-12, 'dt = 2^L / fs');
      const tileSec = rec.tile_bins * Math.pow(2, level) / rec.fs;
      const expectValid = Math.min(rec.tile_bins, Math.ceil(rec.duration_s / t.dt - 1e-9));
      if (tileSec >= rec.duration_s) assert.equal(t.validBins, expectValid, 'valid_bins at the end');
      let finite = 0;
      for (const x of t.data) if (Number.isFinite(x)) finite++;
      assert.equal(finite, t.validBins * t.channels * (t.minmax ? 2 : 1), 'NaN exactly past valid_bins');
      if (t.minmax) for (let i = 0; i < t.validBins; i++) assert.ok(t.data[2 * i] <= t.data[2 * i + 1]);
    }
  }
  await assert.rejects(api.recording('synthetic', 'no-such-recording'), (e) => e.status === 404);
});
