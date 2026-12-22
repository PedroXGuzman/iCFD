// Runs the generated kernels with WebGPU. State stays on the GPU; read() copies it back.
import { GAMMA } from './cases.js';
import { RK_A, RK_B } from './timestep.js';
import * as p2 from '../kernels/p2.js';
import * as p3 from '../kernels/p3.js';
import * as p4 from '../kernels/p4.js';

export const KERNELS = { 2: p2, 3: p3, 4: p4 };

const SLOT = 256; // uniform buffer offset alignment
const STAGES = 5;

export async function openDevice() {
  if (!navigator.gpu) throw new Error('This browser has no WebGPU. On iPad it needs iPadOS 26 or later.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('WebGPU is present but no graphics adapter is available.');
  return adapter.requestDevice();
}

export async function compile(device, code, label) {
  const module = device.createShaderModule({ code, label });
  const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
  if (errors.length) throw new Error(`${label} kernel, line ${errors[0].lineNum}: ${errors[0].message}`);
  return module;
}

export class GpuSolver {
  static async create(device, { p, nx, ny, size }) {
    const s = new GpuSolver();
    const n = p + 1, elements = nx * ny, vec4 = 16;
    Object.assign(s, { device, p, nx, ny, size, bytes: elements * n * n * vec4 });

    const { COMPUTE } = GPUShaderStage, { STORAGE, UNIFORM, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
    const buffer = (bytes, usage) => device.createBuffer({ size: bytes, usage });
    s.q = buffer(s.bytes, STORAGE | COPY_DST | COPY_SRC);
    s.k = buffer(s.bytes, STORAGE | COPY_DST);
    s.trace = buffer(elements * 4 * n * vec4, STORAGE);
    s.face = buffer(elements * 2 * n * vec4, STORAGE);
    s.params = buffer(SLOT * STAGES, UNIFORM | COPY_DST);
    s.staging = buffer(s.bytes, COPY_DST | MAP_READ);

    const layout = device.createBindGroupLayout({
      entries: ['uniform', 'storage', 'storage', 'storage', 'storage']
        .map((type, binding) => ({ binding, visibility: COMPUTE, buffer: { type } })),
    });
    s.groups = RK_A.map((_, stage) => device.createBindGroup({
      layout,
      entries: [{ buffer: s.params, offset: stage * SLOT, size: 48 }, ...[s.q, s.k, s.trace, s.face].map(b => ({ buffer: b }))]
        .map((resource, binding) => ({ binding, resource })),
    }));
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    [s.interp, s.riemann, s.update, s.filter] = await Promise.all(['interp', 'riemann', 'update', 'filter'].map(async name =>
      device.createComputePipelineAsync({
        layout: pipelineLayout,
        compute: { module: await compile(device, KERNELS[p][name], `p${p} ${name}`), entryPoint: 'main' },
      })));
    return s;
  }

  setState(q) {
    this.device.queue.writeBuffer(this.q, 0, Float32Array.from(q));
    this.device.queue.writeBuffer(this.k, 0, new Float32Array(this.bytes / 4));
  }

  setStep(dt, damp) {
    const { nx, ny, size } = this, data = new ArrayBuffer(SLOT * STAGES);
    for (let s = 0; s < STAGES; s++) {
      new Uint32Array(data, s * SLOT, 2).set([nx, ny]);
      new Float32Array(data, s * SLOT + 8, 7).set([2 * nx / size, 2 * ny / size, RK_A[s], RK_B[s], dt, GAMMA, damp]);
    }
    this.device.queue.writeBuffer(this.params, 0, data);
    this.dt = dt;
    this.damp = damp;
  }

  // Advance `count` steps of size dt. A nonzero `damp` filters the solution after each one.
  step(count, dt, damp = 0) {
    if (dt !== this.dt || damp !== this.damp) this.setStep(dt, damp);
    const encoder = this.device.createCommandEncoder(), pass = encoder.beginComputePass();
    const gx = Math.ceil(this.nx / 8), gy = Math.ceil(this.ny / 8);
    const run = pipeline => { pass.setPipeline(pipeline); pass.dispatchWorkgroups(gx, gy); };
    for (let c = 0; c < count; c++) {
      for (const group of this.groups) {
        pass.setBindGroup(0, group);
        run(this.interp);
        run(this.riemann);
        run(this.update);
      }
      if (damp) run(this.filter);
    }
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  idle() { return this.device.queue.onSubmittedWorkDone(); }

  // Only one read may be in flight at a time.
  async read() {
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.q, 0, this.staging, 0, this.bytes);
    this.device.queue.submit([encoder.finish()]);
    await this.staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(this.staging.getMappedRange().slice(0));
    this.staging.unmap();
    return out;
  }

  destroy() {
    for (const b of [this.q, this.k, this.trace, this.face, this.params, this.staging]) b.destroy();
  }
}
