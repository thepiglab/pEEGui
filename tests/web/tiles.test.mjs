import test from 'node:test';
import assert from 'node:assert/strict';
import { chooseLevel, tileRange, tileSeconds, tileCount, wantedTiles, coverPieces, TileStore } from '../../eegview/web/js/tiles.js';

test('chooseLevel: at least one bin per device pixel, capped', () => {
  // 10 s at 256 Hz over 1000 css px at dpr 2: 2560 samples / 2000 px -> level 0
  assert.equal(chooseLevel(10, 256, 1000, 2, 12), 0);
  // 60 s: 15360 / 2000 = 7.68 -> floor(log2) = 2
  assert.equal(chooseLevel(60, 256, 1000, 2, 12), 2);
  assert.equal(chooseLevel(28800, 256, 375, 3, 8), 8);
  assert.equal(chooseLevel(0.5, 256, 1000, 1, 12), 0);
  for (const [span, w, dpr] of [[30, 800, 1], [300, 1200, 2], [3600, 375, 3]]) {
    const L = chooseLevel(span, 256, w, dpr, 20);
    const binsPerPx = span * 256 / Math.pow(2, L) / (w * dpr);
    assert.ok(binsPerPx >= 1 && binsPerPx < 2, `${span}: ${binsPerPx}`);
  }
});

test('tileRange covers the view and clamps to the recording', () => {
  const fs = 256, bins = 1024;
  assert.equal(tileSeconds(0, fs, bins), 4);
  assert.deepEqual(tileRange(0, 10, 0, fs, bins, 600), [0, 2]);
  assert.deepEqual(tileRange(4, 8, 0, fs, bins, 600), [1, 1]);   // exact edges
  assert.deepEqual(tileRange(590, 700, 0, fs, bins, 600), [147, 149]);
  assert.equal(tileCount(0, fs, bins, 600), 150);
  assert.equal(tileRange(700, 800, 0, fs, bins, 600), null);
});

test('wantedTiles: centre first, one ahead in the pan direction', () => {
  const w = wantedTiles(8, 12, 0, 256, 1024, 600, 1);   // [8,20) -> tiles 2..4
  assert.equal(w[0], 3);
  assert.deepEqual([...w.slice(0, 3)].sort(), [2, 3, 4]);
  assert.equal(w.at(-1), 5);
  const back = wantedTiles(8, 12, 0, 256, 1024, 600, -1);
  assert.equal(back.at(-1), 1);
  assert.ok(!wantedTiles(0, 4, 0, 256, 1024, 600, -1).includes(-1));
});

test('coverPieces: exact, finer, coarser, partial', () => {
  const fs = 256, bins = 1024;
  const have = new Map();
  const get = (L, I) => have.get(`${L}|${I}`) || null;
  const put = (L, I) => have.set(`${L}|${I}`, { L, I });
  assert.deepEqual(coverPieces(get, 2, 5, fs, bins, 8), []);
  put(4, 1);   // level 4 tile 1 covers level 2 tiles 4..7
  let p = coverPieces(get, 2, 5, fs, bins, 8);
  assert.equal(p.length, 1);
  assert.equal(p[0].level, 4);
  assert.equal(p[0].t0, 5 * tileSeconds(2, fs, bins));
  assert.equal(p[0].t1, 6 * tileSeconds(2, fs, bins));
  put(1, 10); put(1, 11);   // complete finer coverage wins over coarser
  p = coverPieces(get, 2, 5, fs, bins, 8);
  assert.deepEqual(p.map((x) => x.level), [1, 1]);
  put(2, 5);
  p = coverPieces(get, 2, 5, fs, bins, 8);
  assert.equal(p.length, 1); assert.equal(p[0].level, 2);
  have.clear(); put(1, 11);
  p = coverPieces(get, 2, 5, fs, bins, 8);
  assert.deepEqual(p.map((x) => x.tile.I), [11], 'partial finer when nothing else');
});

test('TileStore: limits in flight, aborts unwanted, caches with LRU', async () => {
  const started = [], resolvers = new Map(), aborted = [];
  const store = new TileStore({
    max: 3, maxInFlight: 2,
    fetchTile: (p, signal) => new Promise((res, rej) => {
      started.push(p.index);
      resolvers.set(p.index, res);
      signal.addEventListener('abort', () => { aborted.push(p.index); const e = new Error('a'); e.name = 'AbortError'; rej(e); });
    }),
  });
  const req = (ids) => ids.map((i) => ({ sig: 's', level: 0, index: i, params: { index: i } }));
  store.want(req([1, 2, 3]));
  await Promise.resolve(); await Promise.resolve();
  assert.deepEqual(started, [1, 2]);
  assert.equal(store.inFlightCount, 2);
  store.want(req([3, 4]));             // 1 and 2 are no longer wanted
  await Promise.resolve(); await Promise.resolve();
  assert.deepEqual(aborted.sort(), [1, 2]);
  assert.deepEqual(started, [1, 2, 3, 4]);
  resolvers.get(3)({ id: 3 }); resolvers.get(4)({ id: 4 });
  await new Promise((r) => setTimeout(r, 0));
  assert.ok(store.has('s', 0, 3) && store.has('s', 0, 4));
  for (const i of [5, 6]) { store.want(req([i])); await Promise.resolve(); await Promise.resolve(); resolvers.get(i)({ id: i }); await new Promise((r) => setTimeout(r, 0)); }
  assert.equal(store.cache.size, 3);
  assert.ok(!store.has('s', 0, 3), 'oldest evicted');
  store.get('s', 0, 4);                // touch 4, so 5 is now oldest
  store.want(req([7])); await Promise.resolve(); await Promise.resolve(); resolvers.get(7)({ id: 7 }); await new Promise((r) => setTimeout(r, 0));
  assert.ok(store.has('s', 0, 4) && !store.has('s', 0, 5));
});

test('TileStore: errors are remembered until cleared', async () => {
  let calls = 0;
  const errs = [];
  const store = new TileStore({ fetchTile: async () => { calls++; throw new Error('boom'); }, onError: (k, e) => errs.push(e.message) });
  const r = [{ sig: 's', level: 0, index: 0, params: {} }];
  store.want(r);
  await new Promise((res) => setTimeout(res, 0));
  store.want(r);
  await new Promise((res) => setTimeout(res, 0));
  assert.equal(calls, 1);
  assert.deepEqual(errs, ['boom']);
  assert.ok(store.error('s', 0, 0));
  store.clearErrors();
  await new Promise((res) => setTimeout(res, 0));
  assert.equal(calls, 2);
});
