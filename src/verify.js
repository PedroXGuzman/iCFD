// Grid convergence study on the isentropic vortex. Works with any solver that has
// setState / step / read, so the CPU reference and the GPU run the same check.
import { CASES, initialState } from './cases.js';
import { operators1D } from './operators.js';
import { stableStep } from './timestep.js';
import { averages, densityError } from './diagnostics.js';

// Grids per polynomial degree. Coarse enough that 32-bit rounding stays below the error, and
// doubling each time so the vortex core sits in the same place relative to the elements.
export const VERIFY_GRIDS = { 2: [16, 32, 64], 3: [8, 16, 32], 4: [4, 8, 16] };
export const VERIFY_TIME = 5;

export async function convergence(makeSolver, p, { grids = VERIFY_GRIDS[p], time = VERIFY_TIME, cfl, onRow } = {}) {
  const flow = CASES.vortex, op = operators1D(p), rows = [];
  for (const nx of grids) {
    const q0 = initialState(flow, op, nx, nx), h = flow.size / nx;
    const steps = Math.ceil(time / stableStep(q0, p, h, h, cfl));
    const solver = await makeSolver({ p, nx, ny: nx, size: flow.size });
    solver.setState(q0);
    // Batches keep any single GPU submission short.
    for (let left = steps; left > 0; left -= 50) {
      solver.step(Math.min(left, 50), time / steps);
      await solver.idle?.();
    }
    const q = await solver.read();
    const error = densityError(q, op, flow, nx, nx, time);
    const mass = averages(q, op)[0] / averages(q0, op)[0] - 1;
    solver.destroy?.();
    const prev = rows.at(-1);
    const order = prev ? Math.log(prev.error / error) / Math.log(nx / prev.nx) : null;
    rows.push({ nx, steps, error, mass, order });
    onRow?.(rows.at(-1), rows);
  }
  return rows;
}

// Design order is p + 1. A little slack, since coarse grids are not fully asymptotic.
export const passes = (rows, p) => rows.at(-1).order > p + 0.7;
