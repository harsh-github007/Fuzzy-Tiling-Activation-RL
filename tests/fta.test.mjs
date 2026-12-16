import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fta, tilesUsed } from '../assets/fta.js';

test('paper example: u = 10, k = 4, z in (0, 1] lands in tile 3', () => {
  for (const z of [0.01, 0.5, 1]) assert.deepEqual(fta(z, -10, 10, 4, 0), [0, 0, 1, 0]);
});
test('fuzzy edge matches the Python layer', () => {
  const out = fta(0.2, -1, 1, 4);           // eta = delta = 0.5
  assert.ok(Math.abs(out[1] - 0.8) < 1e-9 && out[2] === 1 && Math.abs(out[3] - 0.7) < 1e-9);
});
test('inputs in [-1, 1] use 2 of 20 tiles when u = 20', () => {
  const zs = Array.from({ length: 200 }, (_, i) => -1 + (i * 1.999) / 199);
  assert.equal(tilesUsed(zs, -20, 20, 20, 0).filter(Boolean).length, 2);
});

test('the fuzzy fringe can respond beyond the nominal bound', () => {
  assert.equal(fta(1.25, -1, 1, 4).at(-1), .75);
  assert.ok(fta(1.6, -1, 1, 4).every(x => x === 0));
});
test('negative outputs still count as used for wide bounds', () => {
  const values = fta(.5, -20, 20, 20);
  assert.equal(values[11], -.5);
  assert.deepEqual(tilesUsed([.5], -20, 20, 20), values.map(v => v !== 0));
});
test('scaling tanh into the tile domain prevents empty vectors', () => {
  for (const u of [.01, 1, 100]) {
    for (const z of [-100,-3,-.5,0,.5,3,100]) {
      assert.ok(fta(u*Math.tanh(z), -u, u, 20).some(x => x === 1));
    }
  }
});
