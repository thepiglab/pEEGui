import test from 'node:test';
import assert from 'node:assert/strict';
import { buildRecRows } from '../../eegview/web/js/ui.js';

const it = (id, group) => ({ id, name: id, group });

test('recordings rows: a group header is a row of its own before each group start', () => {
  const pages = new Map([[0, [it('a1', 'A'), it('a2', 'A'), it('b1', 'B')]]]);
  const rows = buildRecRows(pages, 3, 200);
  assert.deepEqual(rows.map((r) => r.type + (r.group || '') + r.i), ['hA0', 'it0', 'it1', 'hB2', 'it2']);
});

test('recordings rows: unloaded pages are placeholders; a page start continues the previous group when known', () => {
  const p0 = [it('a1', 'A'), it('a2', 'A')], p2 = [it('a5', 'A'), it('c1', 'C')];
  const rows = buildRecRows(new Map([[0, p0], [2, p2]]), 6, 2);
  // page 1 (items 2, 3) unknown -> placeholders; page 2 starts after an unknown item, so its group gets a header.
  assert.deepEqual(rows.map((r) => r.type + r.i), ['h0', 'it0', 'it1', 'ph2', 'ph3', 'h4', 'it4', 'h5', 'it5']);
  const rows2 = buildRecRows(new Map([[0, p0], [1, [it('a3', 'A'), it('a4', 'A')]], [2, p2]]), 6, 2);
  assert.equal(rows2.filter((r) => r.type === 'h').length, 2, 'A continues across pages: one header for A, one for C');
});

test('recordings rows: no group, no headers; a loading page is placeholders', () => {
  assert.deepEqual(buildRecRows(new Map([[0, [it('x'), it('y')]]]), 2, 200).map((r) => r.type), ['it', 'it']);
  assert.deepEqual(buildRecRows(new Map([[0, 'loading']]), 2, 200).map((r) => r.type), ['ph', 'ph']);
});
