import test from 'node:test';
import assert from 'node:assert/strict';
import { CpuSolver } from '../src/cpu.js';
import { CASES, initialState } from '../src/cases.js';
import { averages } from '../src/diagnostics.js';
import { stableStep } from '../src/timestep.js';
import { convergence, passes } from '../src/verify.js';

for (const [p, grids] of [[2, [16, 32]], [3, [12, 24]], [4, [10, 20]]])
  test(`p${p}: vortex error falls at the design order`, async () => {
    const rows = await convergence(o => new CpuSolver(o), p, { grids, time: 3 });
    assert.ok(passes(rows, p), `observed order ${rows.at(-1).order}`);
    for (const r of rows) assert.ok(Math.abs(r.mass) < 1e-11, `mass drift ${r.mass}`);
  });

test('a uniform stream stays uniform', () => {
  const solver = new CpuSolver({ p: 3, nx: 3, ny: 4, size: 1 });
  const q0 = new Float64Array(solver.q.length).map((_, i) => [1.1, 0.4, -0.3, 2.5][i % 4]);
  solver.setState(q0);
  solver.step(20, 1e-3, 0.1);
  solver.q.forEach((v, i) => assert.ok(Math.abs(v - q0[i]) < 1e-12));
});

test('shear layers with the filter conserve mass, momentum and energy', () => {
  const p = 3, nx = 8, flow = CASES.shear, solver = new CpuSolver({ p, nx, ny: nx, size: 1 });
  const q0 = initialState(flow, solver.op, nx, nx), before = averages(q0, solver.op);
  solver.setState(q0);
  solver.step(100, stableStep(q0, p, 1 / nx, 1 / nx), 0.1);
  const after = averages(solver.q, solver.op);
  for (let v = 0; v < 4; v++) assert.ok(Math.abs(after[v] - before[v]) < 1e-11, `variable ${v}`);
});
