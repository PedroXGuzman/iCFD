import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gaussLegendre, legendre, operators1D } from '../src/operators.js';
import { lit } from '../src/codegen.js';
import { ORDERS, kernelFile } from '../tools/generate.js';

const near = (a, b, tol = 1e-12) => assert.ok(Math.abs(a - b) < tol, `${a} vs ${b}`);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

test('Gauss-Legendre rules integrate degree 2n-1 exactly', () => {
  for (let n = 1; n <= 8; n++) {
    const { x, w } = gaussLegendre(n);
    for (let d = 0; d < 2 * n; d++) near(dot(w, x.map(z => z ** d)), d % 2 ? 0 : 2 / (d + 1));
  }
});

for (const p of ORDERS) {
  const o = operators1D(p);

  test(`p${p}: corrected derivative is exact for a continuous polynomial flux`, () => {
    for (let d = 0; d <= p; d++) {
      const f = o.x.map(z => z ** d);
      o.x.forEach((z, i) => near(dot(o.Dc[i], f) + o.gW[i] * (-1) ** d + o.gE[i], d ? d * z ** (d - 1) : 0));
    }
  });

  // With this correction function and Gauss points, FR is identical to nodal DG in weak form.
  test(`p${p}: matches the weak-form discontinuous Galerkin operator`, () => {
    for (let i = 0; i <= p; i++) {
      near(o.gW[i], -o.lW[i] / o.w[i]);
      near(o.gE[i], o.lE[i] / o.w[i]);
      for (let j = 0; j <= p; j++) near(o.Dc[i][j], -o.w[j] / o.w[i] * o.D[j][i]);
    }
  });

  test(`p${p}: filter mode projection leaves lower modes alone`, () => {
    for (let m = 0; m <= p; m++) {
      const f = o.x.map(z => legendre(m, z)[0]);
      o.P.forEach((row, i) => near(dot(row, f), m === p ? f[i] : 0));
    }
  });

  test(`p${p}: checked-in kernels are up to date`, () => {
    assert.equal(readFileSync(new URL(`../kernels/p${p}.js`, import.meta.url), 'utf8'), kernelFile(p));
  });
}

test('kernel literals round-trip to the same 32-bit float', () => {
  for (const v of [1 / 3, 1e-7 / 3, 12345.678, 1, 0.5]) assert.equal(Math.fround(Number(lit(v))), Math.fround(v));
});
