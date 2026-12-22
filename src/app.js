import { CASES, DAMP, initialState } from './cases.js';
import { operators1D } from './operators.js';
import { stableStep } from './timestep.js';
import { averages, densityError } from './diagnostics.js';
import { convergence, passes } from './verify.js';
import { GpuSolver, openDevice } from './gpu.js';
import { FIELDS, View } from './view.js';
import { adjust, newPace, stepsDue } from './pacing.js';

const $ = id => document.getElementById(id);
const canvas = $('flow'), root = document.documentElement;

const CHOICES = {
  flow: Object.entries(CASES).map(([id, c]) => [id, c.name]).reverse(),
  field: Object.entries(FIELDS).map(([id, f]) => [id, f.name]),
  p: [[2, 'Quadratic'], [3, 'Cubic'], [4, 'Quartic']],
  nx: [[16, '16'], [32, '32'], [64, '64'], [128, '128'], [256, '256']],
  pace: [['slow', 'Easy to watch'], ['full', 'Full speed']],
};
const ORDER_NAMES = Object.fromEntries(CHOICES.p.map(([p, name]) => [p, name]));

// Nine stops from low to high. The diverging middle is the page background, so still
// fluid disappears into the page and only rotation shows.
const PALETTES = {
  light: {
    diverging: ['#0e3d7e', '#2370cd', '#6aabf1', '#cce3fd', '#ffffff', '#fdd9d6', '#f08a86', '#c93436', '#7d1519'],
    sequential: ['#eef5fe', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e', '#092852'],
    ink: '#14171c',
  },
  dark: {
    diverging: ['#cce3fd', '#6aabf1', '#2370cd', '#173a68', '#171717', '#6a1f22', '#c93436', '#f08a86', '#fdd9d6'],
    sequential: ['#0b1a30', '#0e3d7e', '#1757ac', '#2370cd', '#338ced', '#6aabf1', '#9dc8f7', '#cce3fd', '#eef5fe'],
    ink: '#f1f1ef',
  },
};
const darkQuery = matchMedia('(prefers-color-scheme: dark)');
const palette = () => PALETTES[root.dataset.theme ?? (darkQuery.matches ? 'dark' : 'light')] ?? PALETTES.light;

// ---- Settings -------------------------------------------------------------------------

const settings = { flow: 'shear', field: 'vorticity', p: 3, nx: 64, pace: 'slow', lines: false, filter: true };
try {
  const saved = JSON.parse(localStorage.getItem('icfd') ?? '{}');
  for (const [k, list] of Object.entries(CHOICES)) if (list.some(([id]) => id === saved[k])) settings[k] = saved[k];
  for (const k of ['lines', 'filter']) if (typeof saved[k] === 'boolean') settings[k] = saved[k];
} catch { /* storage is optional */ }
const save = () => { try { localStorage.setItem('icfd', JSON.stringify(settings)); } catch { /* optional */ } };

for (const [name, list] of Object.entries(CHOICES)) {
  const box = document.querySelector(`fieldset[data-name=${name}]`);
  for (const [value, text] of list) {
    const label = document.createElement('label'), input = document.createElement('input'), span = document.createElement('span');
    Object.assign(input, { type: 'radio', name, id: `${name}-${value}`, checked: settings[name] === value });
    span.textContent = text;
    input.addEventListener('change', () => change(name, value));
    label.append(input, span);
    box.append(label);
  }
}
for (const name of ['lines', 'filter']) {
  $(name).checked = settings[name];
  $(name).addEventListener('change', e => change(name, e.target.checked));
}

function change(name, value) {
  settings[name] = value;
  if (name === 'flow') $('filter').checked = settings.filter = CASES[value].filter;
  save();
  if (['flow', 'p', 'nx'].includes(name)) rebuild();
  dirty = true;
}

// ---- Simulation -----------------------------------------------------------------------

let device, sim = null, playing = true, checking = false, dirty = true, buildId = 0;

function notice(text) { $('notice').textContent = text; $('notice').hidden = !text; }

function setPlaying(on) {
  playing = on;
  $('play').textContent = on ? 'Pause' : 'Play';
}

function dispose(s) { s?.solver.destroy(); s?.view.destroy(); }

async function rebuild() {
  const id = ++buildId, { flow: name, p, nx } = settings, flow = CASES[name];
  try {
    const solver = await GpuSolver.create(device, { p, nx, ny: nx, size: flow.size });
    const view = await View.create(device, canvas, solver);
    if (id !== buildId) return dispose({ solver, view });
    const old = sim;
    sim = { flow, p, nx, solver, view, op: operators1D(p) };
    dispose(old);
    restart();
  } catch (e) { fail(e); }
}

function restart() {
  if (!sim) return;
  const q = initialState(sim.flow, sim.op, sim.nx, sim.nx), h = sim.flow.size / sim.nx;
  sim.solver.setState(q);
  Object.assign(sim, {
    t: 0, dt: stableStep(q, sim.p, h, h), mass0: averages(q, sim.op)[0], run: (sim.run ?? 0) + 1,
    pace: newPace(performance.now()), nextLook: 0, steps: 0, since: performance.now(),
  });
  $('points').textContent = (sim.nx * sim.nx * (sim.p + 1) ** 2).toLocaleString('en');
  $('errorRow').hidden = !sim.flow.exact;
  $('coarse').hidden = sim.flow !== CASES.shear || sim.nx > 32;
  $('mass').textContent = $('error').textContent = $('rate').textContent = $('dofs').textContent = '–';
  notice('');
  setPlaying(true);
  dirty = true;
}

// One batch of steps, then a picture. The next batch waits for both, so the time measured
// here is the solver's alone.
async function advance(s, now) {
  const count = stepsDue(s.pace, now, settings.pace === 'full' ? Infinity : s.flow.pace / s.dt);
  if (!count) return;
  s.busy = true;
  const start = performance.now();
  s.solver.step(count, s.dt, settings.filter ? DAMP : 0);
  s.t += count * s.dt;
  s.steps += count;
  const solved = s.solver.idle().then(() => adjust(s.pace, count, performance.now() - start));
  draw(s);
  await Promise.all([solved, s.solver.idle()]);
  s.busy = false;
}

// Copy the state back now and then for the readouts, and to catch a run that has failed.
async function look(s) {
  s.looking = true;
  const { t, run } = s, q = await s.solver.read(), start = performance.now();
  if (s === sim && run === s.run) {
    const h = s.flow.size / s.nx, dt = stableStep(q, s.p, h, h), mass = averages(q, s.op)[0];
    if (!(dt > 0) || !Number.isFinite(mass)) {
      setPlaying(false);
      notice(`This run became unstable near time ${t.toFixed(2)}. ${settings.filter ? 'Try more elements per side' : 'Turn on the stabilising filter or use more elements'}, then restart.`);
    } else {
      s.dt = dt;
      $('mass').textContent = power(mass / s.mass0 - 1);
      if (s.flow.exact) $('error').textContent = power(densityError(q, s.op, s.flow, s.nx, s.nx, t));
      const rate = s.steps / ((start - s.since) / 1000);
      if (playing && s.steps) {
        $('rate').textContent = Math.round(rate).toLocaleString('en');
        $('dofs').textContent = big(rate * 5 * q.length);
      }
    }
    s.steps = 0;
    s.since = performance.now();
  }
  // Keep this bookkeeping under about a tenth of the time, however large the grid.
  s.nextLook = performance.now() + Math.max(500, 10 * (performance.now() - start));
  s.looking = false;
}

function frame(now) {
  requestAnimationFrame(frame);
  const s = sim;
  if (!s || checking) return;
  if (playing && !s.busy) advance(s, now).catch(fail);
  else if (!playing) s.pace.last = now;
  if (playing && !s.looking && now > s.nextLook) look(s).catch(fail);
  if (dirty && !s.busy) draw(s);
}

function draw(s) {
  dirty = false;
  const colours = palette(), field = FIELDS[settings.field], [lo, hi] = s.flow.ranges[settings.field];
  const stops = field.diverging ? colours.diverging : colours.sequential;
  s.view.draw({ field: settings.field, lo, hi, lines: settings.lines, stops, ink: colours.ink });
  $('time').textContent = s.t.toFixed(2);
  const key = [settings.field, lo, hi, ...stops].join();
  if (key === draw.key) return;
  draw.key = key;
  $('bar').style.background = `linear-gradient(90deg, ${stops.join(', ')})`;
  $('lo').textContent = String(lo).replace('-', '−');
  $('hi').textContent = hi;
  $('what').textContent = field.name;
}

// ---- Accuracy check -------------------------------------------------------------------

async function runCheck() {
  const p = settings.p, body = $('results').tBodies[0];
  checking = true;
  const controls = [$('check'), $('play'), $('restart'), ...$('settings').elements];
  controls.forEach(c => { c.disabled = true; });
  body.replaceChildren();
  $('results').hidden = false;
  $('verdict').textContent = 'Running. The live picture is paused.';
  try {
    const rows = await convergence(o => GpuSolver.create(device, o), p, {
      onRow(r) {
        const tr = body.insertRow();
        for (const text of [`${r.nx} × ${r.nx}`, power(r.error), r.order?.toFixed(2) ?? '–']) tr.insertCell().textContent = text;
      },
    });
    const kind = `${ORDER_NAMES[p]} elements should reach order ${p + 1}, and this device measured ${rows.at(-1).order.toFixed(2)}.`;
    $('verdict').textContent = `${passes(rows, p) ? 'Passed.' : 'Did not pass.'} ${kind}`;
  } catch (e) { $('verdict').textContent = `The check stopped: ${e.message}`; }
  controls.forEach(c => { c.disabled = false; });
  checking = false;
  if (sim) { sim.pace.last = sim.since = performance.now(); sim.steps = 0; }
}

// ---- Formatting and start-up ----------------------------------------------------------

const SUPER = '⁰¹²³⁴⁵⁶⁷⁸⁹';
function power(v) {
  if (v === 0) return '0';
  const [m, e] = v.toExponential(1).split('e');
  return `${m.replace('-', '−')} × 10${e.replace('+', '').replace('-', '⁻').replace(/\d/g, d => SUPER[d])}`;
}
const big = v => (v >= 1e9 ? `${(v / 1e9).toFixed(2)} billion` : `${(v / 1e6).toFixed(1)} million`);

function fail(e) {
  console.error(e);
  setPlaying(false);
  buildId++;
  sim = null;
  for (const c of [$('check'), $('play'), $('restart')]) c.disabled = true;
  notice(e.message);
}

function resize() {
  const side = Math.min(1600, Math.max(64, Math.round(canvas.clientWidth * devicePixelRatio)));
  if (canvas.width !== side) canvas.width = canvas.height = side;
  dirty = true;
}
const sizes = new ResizeObserver(resize);
sizes.observe(canvas);
const themes = new MutationObserver(() => { dirty = true; });
themes.observe(root, { attributes: true, attributeFilter: ['data-theme'] });
darkQuery.addEventListener('change', () => { dirty = true; });

$('play').addEventListener('click', () => setPlaying(!playing));
$('restart').addEventListener('click', restart);
$('check').addEventListener('click', runCheck);
$('settings').addEventListener('submit', e => e.preventDefault());

try {
  device = await openDevice();
  device.lost.then(() => fail(new Error('The graphics chip was reset. Reload the page to carry on.')));
  device.addEventListener('uncapturederror', e => fail(new Error(`Graphics error: ${e.error.message}`)));
  await rebuild();
  requestAnimationFrame(frame);
} catch (e) { fail(e); }
