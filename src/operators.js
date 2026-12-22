// Flux reconstruction operators for tensor-product quads, built in double precision.
//
// Solution points are Gauss-Legendre in each direction. Point (i, j) of an element has
// index i + n*j, with i along x. Matrices are plain arrays of rows.

// Legendre polynomial of degree k and its derivative at x.
export function legendre(k, x) {
  let p0 = 1, p1 = x, d0 = 0, d1 = 1;
  if (k === 0) return [1, 0];
  for (let m = 2; m <= k; m++) {
    const p2 = ((2 * m - 1) * x * p1 - (m - 1) * p0) / m;
    const d2 = d0 + (2 * m - 1) * p1;
    [p0, p1, d0, d1] = [p1, p2, d1, d2];
  }
  return [p1, d1];
}

export function gaussLegendre(n) {
  const x = new Array(n), w = new Array(n);
  for (let i = 0; i < n; i++) {
    let z = -Math.cos(Math.PI * (i + 0.75) / (n + 0.5));
    for (let it = 0; it < 100; it++) {
      const [p, d] = legendre(n, z);
      const dz = p / d;
      z -= dz;
      if (Math.abs(dz) < 1e-16) break;
    }
    const d = legendre(n, z)[1];
    x[i] = z;
    w[i] = 2 / ((1 - z * z) * d * d);
  }
  if (n % 2) x[(n - 1) / 2] = 0;
  return { x, w };
}

// Monomial coefficients (lowest power first) of each Lagrange basis polynomial.
export function lagrangeCoeffs(nodes) {
  return nodes.map((xi, i) => {
    let c = [1];
    nodes.forEach((xm, m) => {
      if (m === i) return;
      const next = new Array(c.length + 1).fill(0);
      c.forEach((ck, k) => {
        next[k + 1] += ck / (xi - xm);
        next[k] -= ck * xm / (xi - xm);
      });
      c = next;
    });
    return c;
  });
}

const lagrangeAt = (nodes, i, x) =>
  nodes.reduce((v, xm, m) => (m === i ? v : v * (x - xm) / (nodes[i] - xm)), 1);

// Rows: target points. Columns: nodes.
export const interpolation = (nodes, targets) =>
  targets.map(x => nodes.map((_, i) => lagrangeAt(nodes, i, x)));

function differentiation(nodes) {
  const n = nodes.length;
  const bary = nodes.map((xi, i) => nodes.reduce((v, xm, m) => (m === i ? v : v / (xi - xm)), 1));
  return nodes.map((xi, i) => {
    const row = nodes.map((xj, j) => (i === j ? 0 : bary[j] / bary[i] / (xi - xj)));
    row[i] = -row.reduce((a, b) => a + b, 0);
    return row;
  });
}

export function operators1D(p) {
  const n = p + 1;
  const { x, w } = gaussLegendre(n);
  const D = differentiation(x);
  const [lW, lE] = interpolation(x, [-1, 1]);

  // Derivatives of the correction functions that recover nodal DG (VCJH, c = 0):
  //   gW = (-1)^p/2 (L_p - L_{p+1}),   gE = 1/2 (L_p + L_{p+1})
  const sign = p % 2 ? -1 : 1;
  const gW = x.map(z => 0.5 * sign * (legendre(p, z)[1] - legendre(p + 1, z)[1]));
  const gE = x.map(z => 0.5 * (legendre(p, z)[1] + legendre(p + 1, z)[1]));

  // d/dx of the corrected flux = Dc f + gW fW* + gE fE*. The discontinuous flux at each
  // face is interpolated from the solution points, so its correction folds into Dc.
  const Dc = D.map((row, i) => row.map((d, j) => d - gW[i] * lW[j] - gE[i] * lE[j]));

  // Projection onto the highest Legendre mode, used by the stabilising filter.
  const top = x.map(z => legendre(p, z)[0]);
  const top2 = 2 / (2 * p + 1);
  const P = top.map(ti => top.map((tj, j) => ti * tj * w[j] / top2));

  return { p, n, x, w, D, Dc, lW, lE, gW, gE, P };
}

const zeros = (r, c) => Array.from({ length: r }, () => new Array(c).fill(0));

// The 2D element matrices. They are mostly zeros; the code generator strips those out.
export function operators2D(p) {
  const o = operators1D(p), { n } = o, N = n * n;
  const interp = zeros(4 * n, N);            // solution points -> W, E, S, N face points
  const divX = zeros(N, N), divY = zeros(N, N);
  const corrX = zeros(N, 2 * n);             // [W face | E face]
  const corrY = zeros(N, 2 * n);             // [S face | N face]
  const topX = zeros(N, N), topY = zeros(N, N);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const row = i + n * j;
    interp[j][row] = o.lW[i];
    interp[n + j][row] = o.lE[i];
    interp[2 * n + i][row] = o.lW[j];
    interp[3 * n + i][row] = o.lE[j];
    corrX[row][j] = o.gW[i];
    corrX[row][n + j] = o.gE[i];
    corrY[row][i] = o.gW[j];
    corrY[row][n + i] = o.gE[j];
    for (let k = 0; k < n; k++) {
      divX[row][k + n * j] = o.Dc[i][k];
      divY[row][i + n * k] = o.Dc[j][k];
      topX[row][k + n * j] = o.P[i][k];
      topY[row][i + n * k] = o.P[j][k];
    }
  }
  return { ...o, N, interp, divX, divY, corrX, corrY, topX, topY };
}
