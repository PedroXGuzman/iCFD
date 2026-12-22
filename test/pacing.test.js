import test from 'node:test';
import assert from 'node:assert/strict';
import { adjust, newPace, stepsDue } from '../src/pacing.js';

test('a frame stamped before the reset runs no steps', () => {
  const pace = newPace(1000);
  assert.equal(stepsDue(pace, 990, 500), 0);
  assert.equal(stepsDue(pace, 990, 500), 0);
  assert.ok(pace.owed >= 0);
});

test('paced playback averages the requested rate', () => {
  const pace = { ...newPace(0), budget: 50 };
  let total = 0;
  for (let f = 1; f <= 600; f++) total += stepsDue(pace, f * 1000 / 60, 100);
  assert.ok(Math.abs(total - 1000) <= 1, `${total}`);
});

test('the batch grows on a fast GPU, shrinks on a slow one, and never reaches zero', () => {
  const run = msPerStep => {
    const pace = newPace(0);
    for (let f = 1; f < 100; f++) { const c = stepsDue(pace, f * 16, Infinity); assert.ok(c >= 1); adjust(pace, c, c * msPerStep); }
    return pace.budget;
  };
  assert.ok(Math.abs(run(0.2) - 60) < 8, `${run(0.2)}`);
  assert.equal(run(50), 1);
});
