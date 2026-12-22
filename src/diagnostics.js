import { gaussLegendre, interpolation } from './operators.js';

// Domain averages of the conserved variables plus kinetic energy, by Gauss quadrature.
export function averages(q, op) {
  const { n, w } = op, N4 = n * n * 4, sum = [0, 0, 0, 0, 0];
  for (let e = 0; e < q.length; e += N4)
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const o = e + 4 * (i + n * j), ww = w[i] * w[j] / 4;
      for (let v = 0; v < 4; v++) sum[v] += ww * q[o + v];
      sum[4] += ww * 0.5 * (q[o + 1] ** 2 + q[o + 2] ** 2) / q[o];
    }
  return sum.map(s => s / (q.length / N4));
}

// RMS density error against the exact solution. Measured on a finer set of points than
// the solution points, where high-order schemes can look better than they are.
export function densityError(q, op, flow, nx, ny, t) {
  const { n, x } = op, m = n + 2, g = gaussLegendre(m), I = interpolation(x, g.x);
  const hx = flow.size / nx, hy = flow.size / ny, half = new Float64Array(m * n);
  let sum = 0;
  for (let ey = 0; ey < ny; ey++) for (let ex = 0; ex < nx; ex++) {
    const b = (ey * nx + ex) * n * n * 4;
    for (let j = 0; j < n; j++) for (let a = 0; a < m; a++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += I[a][i] * q[b + 4 * (i + n * j)];
      half[a + m * j] = s;
    }
    for (let c = 0; c < m; c++) for (let a = 0; a < m; a++) {
      let s = 0;
      for (let j = 0; j < n; j++) s += I[c][j] * half[a + m * j];
      const ex0 = flow.state(hx * (ex + 0.5 + 0.5 * g.x[a]), hy * (ey + 0.5 + 0.5 * g.x[c]), t)[0];
      sum += g.w[a] * g.w[c] / 4 * (s - ex0) ** 2;
    }
  }
  return Math.sqrt(sum / (nx * ny));
}
