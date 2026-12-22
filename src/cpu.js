// Double-precision reference solver. Written as plain loops over the 1D operators, on
// purpose: it shares no code with the generated GPU kernels, so agreement means something.
import { operators1D } from './operators.js';
import { GAMMA } from './cases.js';
import { RK_A, RK_B } from './timestep.js';

function flux(q, o, dir, f) {
  const r = q[o], ru = q[o + 1], rv = q[o + 2], E = q[o + 3];
  const vel = (dir ? rv : ru) / r;
  const p = (GAMMA - 1) * (E - 0.5 * (ru * ru + rv * rv) / r);
  f[0] = r * vel;
  f[1] = ru * vel + (dir ? 0 : p);
  f[2] = rv * vel + (dir ? p : 0);
  f[3] = (E + p) * vel;
}

const pressure = Q => (GAMMA - 1) * (Q[3] - 0.5 * (Q[1] * Q[1] + Q[2] * Q[2]) / Q[0]);

// HLLC common flux. It keeps slow shear and density waves sharp; the simpler Rusanov flux
// smears them at low Mach number and costs even-degree elements about half an order.
const fL = new Float64Array(4), fR = new Float64Array(4);
function hllc(L, R, dir, out) {
  const nrm = 1 + dir, tan = 2 - dir;
  const uL = L[nrm] / L[0], uR = R[nrm] / R[0], pL = pressure(L), pR = pressure(R);
  const a = Math.sqrt(L[0]), b = Math.sqrt(R[0]);
  const roe = (l, r) => (a * l + b * r) / (a + b);
  const u = roe(uL, uR), ut = roe(L[tan] / L[0], R[tan] / R[0]);
  const H = roe((L[3] + pL) / L[0], (R[3] + pR) / R[0]);
  const c = Math.sqrt((GAMMA - 1) * (H - 0.5 * (u * u + ut * ut)));
  const sL = Math.min(uL - Math.sqrt(GAMMA * pL / L[0]), u - c);
  const sR = Math.max(uR + Math.sqrt(GAMMA * pR / R[0]), u + c);
  const mL = L[0] * (sL - uL), mR = R[0] * (sR - uR);
  const sM = (pR - pL + mL * uL - mR * uR) / (mL - mR);
  const [Q, F, s, m, un, p] = sM >= 0 ? [L, fL, Math.min(sL, 0), mL, uL, pL] : [R, fR, Math.max(sR, 0), mR, uR, pR];
  flux(Q, 0, dir, F);
  if (s === 0) { out.set(F); return; }
  const r = m / (s - sM);
  out[0] = F[0] + s * (r - Q[0]);
  out[nrm] = F[nrm] + s * (r * sM - Q[nrm]);
  out[tan] = F[tan] + s * (r * Q[tan] / Q[0] - Q[tan]);
  out[3] = F[3] + s * (r * (Q[3] / Q[0] + (sM - un) * (sM + p / m)) - Q[3]);
}

export class CpuSolver {
  constructor({ p, nx, ny, size }) {
    Object.assign(this, { p, nx, ny, op: operators1D(p), hx: size / nx, hy: size / ny });
    const n = p + 1;
    this.q = new Float64Array(nx * ny * n * n * 4);
    this.k = new Float64Array(this.q.length);
    this.r = new Float64Array(this.q.length);
  }

  setState(q) { this.q.set(q); this.k.fill(0); }
  async read() { return this.q; }

  // Add d(flux)/d(dir) to the residual, one line of points at a time.
  sweep(dir) {
    const { nx, ny, q, r, op } = this, { n, lW, lE, gW, gE, Dc } = op, N4 = n * n * 4;
    const scale = 2 / (dir ? this.hy : this.hx);
    const step = 4 * (dir ? n : 1), across = 4 * (dir ? 1 : n);
    const L = new Float64Array(4), R = new Float64Array(4);
    const f = new Float64Array(4 * n), tmp = new Float64Array(4);
    const face = (eL, eR, line, out) => {
      L.fill(0); R.fill(0);
      for (let k = 0; k < n; k++) for (let v = 0; v < 4; v++) {
        L[v] += lE[k] * q[eL * N4 + line * across + k * step + v];
        R[v] += lW[k] * q[eR * N4 + line * across + k * step + v];
      }
      hllc(L, R, dir, out);
    };
    const lo = new Float64Array(4), hi = new Float64Array(4);
    for (let ey = 0; ey < ny; ey++) for (let ex = 0; ex < nx; ex++) {
      const e = ey * nx + ex;
      const next = dir ? ((ey + 1) % ny) * nx + ex : ey * nx + (ex + 1) % nx;
      const prev = dir ? ((ey + ny - 1) % ny) * nx + ex : ey * nx + (ex + nx - 1) % nx;
      for (let line = 0; line < n; line++) {
        face(prev, e, line, lo);
        face(e, next, line, hi);
        const base = e * N4 + line * across;
        for (let k = 0; k < n; k++) { flux(q, base + k * step, dir, tmp); f.set(tmp, 4 * k); }
        for (let i = 0; i < n; i++) for (let v = 0; v < 4; v++) {
          let d = gW[i] * lo[v] + gE[i] * hi[v];
          for (let k = 0; k < n; k++) d += Dc[i][k] * f[4 * k + v];
          r[base + i * step + v] += scale * d;
        }
      }
    }
  }

  // Remove a fraction `s` of the highest mode in each direction.
  filter(s) {
    const { q, op } = this, { n, P } = op, N4 = n * n * 4, line = new Float64Array(n);
    for (const [step, across] of [[4, 4 * n], [4 * n, 4]])
      for (let e = 0; e < q.length; e += N4) for (let l = 0; l < n; l++) for (let v = 0; v < 4; v++) {
        const b = e + l * across + v;
        for (let k = 0; k < n; k++) line[k] = q[b + k * step];
        for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) q[b + i * step] -= s * P[i][k] * line[k];
      }
  }

  step(count, dt, filter = 0) {
    const { q, k, r } = this;
    for (let c = 0; c < count; c++) {
      for (let s = 0; s < 5; s++) {
        r.fill(0);
        this.sweep(0);
        this.sweep(1);
        for (let i = 0; i < q.length; i++) {
          k[i] = RK_A[s] * k[i] - dt * r[i];
          q[i] += RK_B[s] * k[i];
        }
      }
      if (filter) this.filter(filter);
    }
  }
}
