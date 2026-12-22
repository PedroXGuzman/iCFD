import { GAMMA } from './cases.js';

// Carpenter & Kennedy (1994) five-stage, fourth-order Runge-Kutta in 2N-storage form:
//   k <- A k + dt R(u),   u <- u + B k
export const RK_A = [
  0, -567301805773 / 1357537059087, -2404267990393 / 2016746695238,
  -3550918686646 / 2091501179385, -1275806237668 / 842570457699,
];
export const RK_B = [
  1432997174477 / 9575080441755, 5161836677717 / 13612068292357, 1720146321549 / 2090206949498,
  3134564353537 / 4481467310338, 2277821191437 / 14882151754819,
];

// Runs stay stable, with the same error, up to at least 2.0.
export const CFL = 1.2;

// Largest stable step for state q, with the usual 1/(2p+1) high-order penalty.
export function stableStep(q, p, hx, hy, cfl = CFL) {
  let worst = 0;
  for (let o = 0; o < q.length; o += 4) {
    const r = q[o], u = q[o + 1] / r, v = q[o + 2] / r;
    const c = Math.sqrt(GAMMA * (GAMMA - 1) * (q[o + 3] / r - 0.5 * (u * u + v * v)));
    worst = Math.max(worst, (Math.abs(u) + c) / hx + (Math.abs(v) + c) / hy);
  }
  return cfl / (worst * (2 * p + 1));
}
