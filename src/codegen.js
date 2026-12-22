// Turns the element matrices into WGSL with every loop unrolled and every zero dropped,
// in the spirit of PyFR's GiMMiK. Runs offline (tools/generate.js); the app only loads
// the resulting text from kernels/.
import { operators2D, lagrangeCoeffs } from './operators.js';

const EPS = 1e-13;

// Shortest decimal that rounds to the intended 32-bit float.
export function lit(v) {
  const s = Math.fround(v).toPrecision(9);
  return /[.e]/.test(s) ? s : s + '.0';
}

// Sum of row[j] * term(j) with zeros stripped and signs folded in.
function rowSum(row, term) {
  let s = '';
  row.forEach((c, j) => {
    if (Math.abs(c) < EPS) return;
    s += (s ? (c < 0 ? ' - ' : ' + ') : c < 0 ? '-' : '') + `${lit(Math.abs(c))} * ${term(j)}`;
  });
  return s || 'vec4f()';
}

export const nonzeros = M => M.flat().filter(c => Math.abs(c) >= EPS).length;

const range = n => Array.from({ length: n }, (_, i) => i);
const lines = (n, f) => range(n).map(f).join('\n');

const COMMON = `struct Params {
  nx : u32, ny : u32,      // elements in x and y
  sx : f32, sy : f32,      // 2/hx, 2/hy: reference-to-physical derivative scaling
  a : f32, b : f32,        // Runge-Kutta coefficients for this stage
  dt : f32, gamma : f32,
  damp : f32,              // share of the highest mode the filter removes per step
}
@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read_write> q : array<vec4f>;      // rho, rho u, rho v, E
@group(0) @binding(2) var<storage, read_write> k : array<vec4f>;      // Runge-Kutta register
@group(0) @binding(3) var<storage, read_write> trace : array<vec4f>;  // q at face points: W E S N
@group(0) @binding(4) var<storage, read_write> face : array<vec4f>;   // common flux on faces: E N
`;

const FLUX = `fn pressure(s : vec4f) -> f32 {
  return (P.gamma - 1.0) * (s.w - 0.5 * (s.y * s.y + s.z * s.z) / s.x);
}
fn flux_x(s : vec4f) -> vec4f {
  let u = s.y / s.x;
  let p = pressure(s);
  return vec4f(s.y, s.y * u + p, s.z * u, (s.w + p) * u);
}
fn flux_y(s : vec4f) -> vec4f {
  return flux_x(s.xzyw).xzyw;
}
`;

// HLLC in the x direction; y faces swap the momentum components on the way in and out.
const HLLC = `fn hllc(l : vec4f, r : vec4f) -> vec4f {
  let ul = l.y / l.x;
  let ur = r.y / r.x;
  let pl = pressure(l);
  let pr = pressure(r);
  let wl = sqrt(l.x);
  let wr = sqrt(r.x);
  let iw = 1.0 / (wl + wr);
  let u = (wl * ul + wr * ur) * iw;
  let v = (wl * l.z / l.x + wr * r.z / r.x) * iw;
  let h = (wl * (l.w + pl) / l.x + wr * (r.w + pr) / r.x) * iw;
  let c = sqrt((P.gamma - 1.0) * (h - 0.5 * (u * u + v * v)));
  let sl = min(ul - sqrt(P.gamma * pl / l.x), u - c);
  let sr = max(ur + sqrt(P.gamma * pr / r.x), u + c);
  let ml = l.x * (sl - ul);
  let mr = r.x * (sr - ur);
  let sm = (pr - pl + ml * ul - mr * ur) / (ml - mr);
  if (sm >= 0.0) {
    return flux_x(l) + min(sl, 0.0) * (star(l, sl, ml, ul, pl, sm) - l);
  }
  return flux_x(r) + max(sr, 0.0) * (star(r, sr, mr, ur, pr, sm) - r);
}
fn star(s : vec4f, wave : f32, m : f32, un : f32, p : f32, sm : f32) -> vec4f {
  return m / (wave - sm) * vec4f(1.0, sm, s.z / s.x, s.w / s.x + (sm - un) * (sm + p / m));
}
`;

const entry = body => `@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id : vec3u) {
  if (id.x >= P.nx || id.y >= P.ny) { return; }
  let e = id.y * P.nx + id.x;
${body}
}
`;

export function generateKernels(p) {
  const op = operators2D(p), { n, N } = op, F = 4 * n;

  const interp = COMMON + entry(`  let b = e * ${N}u;
  let t = e * ${F}u;
${lines(N, i => `  let q${i} = q[b + ${i}u];`)}
${lines(F, f => `  trace[t + ${f}u] = ${rowSum(op.interp[f], j => `q${j}`)};`)}`);

  const riemann = COMMON + FLUX + HLLC + entry(`  let east = id.y * P.nx + select(id.x + 1u, 0u, id.x + 1u == P.nx);
  let north = select(id.y + 1u, 0u, id.y + 1u == P.ny) * P.nx + id.x;
  let t = e * ${F}u;
  let te = east * ${F}u;
  let tn = north * ${F}u;
  let c = e * ${2 * n}u;
${lines(n, j => `  face[c + ${j}u] = hllc(trace[t + ${n + j}u], trace[te + ${j}u]);`)}
${lines(n, i => `  face[c + ${n + i}u] = hllc(trace[t + ${3 * n + i}u].xzyw, trace[tn + ${2 * n + i}u].xzyw).xzyw;`)}`);

  const update = COMMON + FLUX + entry(`  let west = id.y * P.nx + select(id.x - 1u, P.nx - 1u, id.x == 0u);
  let south = select(id.y - 1u, P.ny - 1u, id.y == 0u) * P.nx + id.x;
  let b = e * ${N}u;
  let c = e * ${2 * n}u;
  let cw = west * ${2 * n}u;
  let cs = south * ${2 * n}u;
${lines(N, i => `  let q${i} = q[b + ${i}u];`)}
${lines(N, i => `  let f${i} = flux_x(q${i});`)}
${lines(N, i => `  let g${i} = flux_y(q${i});`)}
${lines(n, j => `  let x${j} = face[cw + ${j}u];\n  let x${n + j} = face[c + ${j}u];`)}
${lines(n, i => `  let y${i} = face[cs + ${n + i}u];\n  let y${n + i} = face[c + ${n + i}u];`)}
${lines(N, i => `  let r${i} = P.sx * (${rowSum([...op.divX[i], ...op.corrX[i]], j => (j < N ? `f${j}` : `x${j - N}`))})
    + P.sy * (${rowSum([...op.divY[i], ...op.corrY[i]], j => (j < N ? `g${j}` : `y${j - N}`))});
  let k${i} = P.a * k[b + ${i}u] - P.dt * r${i};
  k[b + ${i}u] = k${i};
  q[b + ${i}u] = q${i} + P.b * k${i};`)}`);

  const filter = COMMON + entry(`  let b = e * ${N}u;
${lines(N, i => `  let q${i} = q[b + ${i}u];`)}
${lines(N, i => `  let a${i} = q${i} - P.damp * (${rowSum(op.topX[i], j => `q${j}`)});`)}
${lines(N, i => `  q[b + ${i}u] = a${i} - P.damp * (${rowSum(op.topY[i], j => `a${j}`)});`)}`);

  return { interp, riemann, update, filter, sample: sampler(op) };
}

// Evaluates the solution polynomial and its gradient anywhere inside an element, so the
// picture shows the actual high-order field and not values smeared between points.
function sampler({ n, x }) {
  const C = lagrangeCoeffs(x);
  const horner = c => c.reduceRight((s, ck) =>
    (s ? `(${s}) * x ${ck < 0 ? '-' : '+'} ${lit(Math.abs(ck))}` : lit(ck)), '');
  const vec = f => `array<f32, ${n}>(${range(n).map(i => '\n    ' + horner(f(C[i]))).join(',')}\n  )`;
  return `struct Sample { q : vec4f, dx : vec4f, dy : vec4f }
fn basis(x : f32) -> array<f32, ${n}> {
  return ${vec(c => c)};
}
fn slope(x : f32) -> array<f32, ${n}> {
  return ${vec(c => c.slice(1).map((ck, m) => ck * (m + 1)))};
}
// xi, eta in [-1, 1] within element e. Derivatives are in reference coordinates.
fn sample_at(e : u32, xi : f32, eta : f32) -> Sample {
  var lx = basis(xi);
  var ly = basis(eta);
  var mx = slope(xi);
  var my = slope(eta);
  var s = Sample(vec4f(), vec4f(), vec4f());
  for (var j = 0u; j < ${n}u; j++) {
    for (var i = 0u; i < ${n}u; i++) {
      let v = q[e * ${n * n}u + j * ${n}u + i];
      s.q += lx[i] * ly[j] * v;
      s.dx += mx[i] * ly[j] * v;
      s.dy += lx[i] * my[j] * v;
    }
  }
  return s;
}
`;
}
