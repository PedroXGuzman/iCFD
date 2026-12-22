// Draws the flow by evaluating the solution polynomial at every pixel.
import { KERNELS, compile } from './gpu.js';

export const FIELDS = {
  vorticity: { name: 'Vorticity', diverging: true },
  density: { name: 'Density' },
  speed: { name: 'Speed' },
};
const FIELD_IDS = Object.keys(FIELDS);
const STOPS = 9;

const shader = sample => `struct View {
  nx : f32, ny : f32, size : f32, lo : f32,
  hi : f32, field : f32, lines : f32, pixels : f32,
  ink : vec4f,
  stops : array<vec4f, ${STOPS}>,
}
@group(0) @binding(0) var<uniform> V : View;
@group(0) @binding(1) var<storage, read> q : array<vec4f>;
${sample}
struct Corner { @builtin(position) pos : vec4f, @location(0) uv : vec2f }
@vertex fn vs(@builtin(vertex_index) i : u32) -> Corner {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return Corner(vec4f(uv * 2.0 - 1.0, 0.0, 1.0), uv);
}
@fragment fn fs(c : Corner) -> @location(0) vec4f {
  let n = vec2f(V.nx, V.ny);
  let g = clamp(c.uv, vec2f(0.0), vec2f(0.999999)) * n;
  let cell = min(floor(g), n - 1.0);
  let r = g - cell;
  let s = sample_at(u32(cell.y) * u32(V.nx) + u32(cell.x), 2.0 * r.x - 1.0, 2.0 * r.y - 1.0);
  let vel = s.q.yz / s.q.x;
  var f = s.q.x;
  if (V.field < 0.5) {
    let dvdx = (s.dx.z - vel.y * s.dx.x) / s.q.x * 2.0 * V.nx / V.size;
    let dudy = (s.dy.y - vel.x * s.dy.x) / s.q.x * 2.0 * V.ny / V.size;
    f = dvdx - dudy;
  } else if (V.field > 1.5) {
    f = length(vel);
  }
  let t = clamp((f - V.lo) / (V.hi - V.lo), 0.0, 1.0) * ${STOPS - 1}.0;
  let i = min(u32(t), ${STOPS - 2}u);
  var colour = mix(V.stops[i].rgb, V.stops[i + 1u].rgb, t - f32(i));
  let edge = min(min(r.x, 1.0 - r.x) * V.pixels / V.nx, min(r.y, 1.0 - r.y) * V.pixels / V.ny);
  colour = mix(colour, V.ink.rgb, V.lines * 0.22 * clamp(1.0 - edge, 0.0, 1.0));
  return vec4f(colour, 1.0);
}
`;

const rgba = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255).concat(1);

export class View {
  static async create(device, canvas, solver) {
    const v = new View();
    const format = navigator.gpu.getPreferredCanvasFormat();
    Object.assign(v, { device, canvas, solver, context: canvas.getContext('webgpu') });
    v.context.configure({ device, format, alphaMode: 'opaque' });
    const module = await compile(device, shader(KERNELS[solver.p].sample), 'view');
    v.pipeline = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
    v.uniforms = device.createBuffer({ size: 48 + 16 * STOPS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    v.group = device.createBindGroup({
      layout: v.pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: v.uniforms } }, { binding: 1, resource: { buffer: solver.q } }],
    });
    return v;
  }

  // stops: nine hex colours from low to high. ink: hex colour of the element outlines.
  draw({ field, lo, hi, lines, stops, ink }) {
    const { device, solver: s, canvas } = this;
    device.queue.writeBuffer(this.uniforms, 0, new Float32Array([
      s.nx, s.ny, s.size, lo, hi, FIELD_IDS.indexOf(field), lines ? 1 : 0, canvas.width,
      ...rgba(ink), ...stops.flatMap(rgba),
    ]));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.group);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  destroy() { this.uniforms.destroy(); }
}
