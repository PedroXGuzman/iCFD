// Runs the WebGPU kernels in headless Chromium on its software adapter, so no graphics card
// is needed. Requires Playwright (npm install --no-save playwright, if it is not available).
import test, { before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { serve } from '../tools/serve.js';

const { chromium } = createRequire(import.meta.url)('playwright');
let server, browser, page;

before(async () => {
  server = await serve();
  // The Vulkan flags are only needed for drawing: without them headless canvases crash.
  browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader',
    '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=vulkan'] });
  page = await browser.newPage();
  await page.goto(`http://localhost:${server.address().port}/test/blank.html`);
});
after(async () => { await browser?.close(); server?.close(); });

for (const p of [2, 3, 4])
  test(`p${p}: GPU kernels agree with the double-precision solver`, async () => {
    const worst = await page.evaluate(async p => {
      const [{ CpuSolver }, { GpuSolver, openDevice }, { CASES, initialState }, { stableStep }] =
        await Promise.all(['cpu', 'gpu', 'cases', 'timestep'].map(m => import(`/src/${m}.js`)));
      const device = await openDevice(), problems = [];
      device.addEventListener('uncapturederror', e => problems.push(e.error.message));
      // Unequal cell counts catch swapped axes; the filter is on so its kernel is covered too.
      const grid = { p, nx: 9, ny: 13, size: 1 }, flow = CASES.shear;
      const cpu = new CpuSolver(grid), gpu = await GpuSolver.create(device, grid);
      const q0 = initialState(flow, cpu.op, grid.nx, grid.ny), dt = stableStep(q0, p, 1 / 9, 1 / 13);
      for (const s of [cpu, gpu]) { s.setState(q0); s.step(40, dt, 0.1); }
      const got = await gpu.read();
      if (problems.length) throw new Error(problems[0]);
      let moved = 0, worst = 0;
      cpu.q.forEach((v, i) => {
        moved = Math.max(moved, Math.abs(v - q0[i]));
        worst = Math.max(worst, Math.abs(v - got[i]) / Math.max(1, Math.abs(v)));
      });
      return { moved, worst };
    }, p);
    assert.ok(worst.moved > 1e-2, 'the flow should have changed');
    assert.ok(worst.worst < 2e-5, `largest difference ${worst.worst}`);
  });

for (const p of [2, 3, 4])
  test(`p${p}: design order holds in single precision`, async t => {
    const rows = await page.evaluate(async p => {
      const [{ GpuSolver, openDevice }, { convergence }] =
        await Promise.all(['gpu', 'verify'].map(m => import(`/src/${m}.js`)));
      const device = await openDevice();
      return convergence(o => GpuSolver.create(device, o), p);
    }, p);
    for (const r of rows) t.diagnostic(`${r.nx}x${r.nx}  error ${r.error.toExponential(2)}  order ${r.order?.toFixed(2) ?? '-'}  mass ${r.mass.toExponential(1)}`);
    assert.ok(rows.at(-1).order > p + 0.7, `observed order ${rows.at(-1).order}`);
  });

test('the app runs, reads out the vortex error, and passes its own check', async () => {
  const app = await browser.newPage({ viewport: { width: 360, height: 640 } }), problems = [];
  app.on('pageerror', e => problems.push(e.message));
  app.on('console', m => m.type() === 'error' && !/ERR_|Failed to load/.test(m.text()) && problems.push(m.text()));
  await app.goto(`http://localhost:${server.address().port}/`);
  await app.check('#nx-16', { force: true });
  await app.waitForSelector('#coarse', { state: 'visible' });
  await app.check('#flow-vortex', { force: true });
  await app.waitForFunction(() => Number(document.getElementById('time').textContent) > 0.3);
  await app.waitForTimeout(1500);
  const [m, e] = (await app.textContent('#error')).split(' × 10⁻');
  const error = Number(m) * 10 ** -'⁰¹²³⁴⁵⁶⁷⁸⁹'.indexOf(e);
  assert.ok(error < 3e-4, `live error ${error}`); // one step out of sync would read 8e-4
  await app.click('#check');
  await app.waitForFunction(() => /assed|pass|stopped/.test(document.getElementById('verdict').textContent), null, { timeout: 60000 });
  assert.match(await app.textContent('#verdict'), /^Passed/);
  assert.equal(await app.isVisible('#notice'), false);
  assert.deepEqual(problems, []);
});
