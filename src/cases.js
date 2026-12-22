// Initial conditions on periodic boxes. Each `state(x, y, t)` returns [rho, u, v, p].

export const GAMMA = 1.4;

// Isentropic vortex carried upward at unit speed. It should come back unchanged, so the
// exact solution is known at every time. Constants follow PyFR's Euler vortex example.
const S = 13.5, M = 0.4, R = 1.5;
const wrap = (d, L) => d - L * Math.round(d / L);

const vortex = {
  name: 'Isentropic vortex',
  size: 20,
  exact: true,
  filter: false,
  pace: 1.5, // simulated time units per second of viewing
  ranges: { vorticity: [-3.6, 3.6], density: [0.5, 1], speed: [0, 2.6] },
  state(x, y, t = 0) {
    const dx = wrap(x - 10, 20), dy = wrap(y - 10 - t, 20);
    const f = Math.exp((1 - dx * dx - dy * dy) / (2 * R * R));
    const a = S * f / (2 * Math.PI * R);
    const rho = (1 - S * S * M * M * (GAMMA - 1) * f * f / (8 * Math.PI * Math.PI)) ** (1 / (GAMMA - 1));
    return [rho, a * dy, 1 - a * dx, rho ** GAMMA / (GAMMA * M * M)];
  },
};

// Doubly periodic shear layers that roll up into two vortices. No exact solution.
const shear = {
  name: 'Shear layers',
  size: 1,
  exact: false,
  filter: true,
  pace: 0.12,
  ranges: { vorticity: [-32, 32], density: [0.8, 1.07], speed: [0, 1.5] },
  state(x, y) {
    const rho = 1, mach = 0.3, steep = 40;
    const u = y <= 0.5 ? Math.tanh(steep * (y - 0.25)) : Math.tanh(steep * (0.75 - y));
    const v = 0.05 * Math.sin(2 * Math.PI * (x + 0.25));
    return [rho, u, v, 1 / (GAMMA * mach * mach)];
  },
};

// Share of the highest mode the filter removes each step. Enough to stop coarse-grid
// shear-layer runs from blowing up late on, and light enough to cost little energy.
export const DAMP = 0.02;

export const CASES = { vortex, shear };

// Conserved variables at every solution point, laid out [element][point][variable].
export function initialState(flow, op, nx, ny, t = 0) {
  const { n, x } = op, hx = flow.size / nx, hy = flow.size / ny;
  const q = new Float64Array(nx * ny * n * n * 4);
  let o = 0;
  for (let ey = 0; ey < ny; ey++) for (let ex = 0; ex < nx; ex++)
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const [rho, u, v, p] = flow.state(hx * (ex + 0.5 + 0.5 * x[i]), hy * (ey + 0.5 + 0.5 * x[j]), t);
      q[o++] = rho; q[o++] = rho * u; q[o++] = rho * v;
      q[o++] = p / (GAMMA - 1) + 0.5 * rho * (u * u + v * v);
    }
  return q;
}
