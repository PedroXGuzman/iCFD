# iCFD

A small 2D flow solver that runs on an iPad's graphics chip, in Safari, through WebGPU. It uses
the same method as [PyFR](https://www.pyfr.org) (high-order flux reconstruction) but shares no
code with it.

![Two shear layers rolling up into vortices](docs/shear-layers.png)

It needs iPadOS 26 or later, the first version whose Safari includes WebGPU. The page must be
served over HTTPS (or from `localhost`), because browsers turn WebGPU off on plain HTTP pages.

## What it does

- Solves the compressible Euler equations (no viscosity) on a periodic square box.
- Uses quadratic, cubic or quartic elements, on 16 to 256 elements per side.
- Runs two flows: the isentropic vortex, which has an exact solution, and a pair of shear layers.
- Checks its own accuracy on the device: **Run the check** measures the convergence order against
  the exact vortex.

There are no solid shapes, viscosity or shock capturing yet.

## Run it

No build step and no dependencies.

```sh
npm run serve        # then open http://localhost:8080
npm test             # operators, pacing, and the double-precision solver
npm run test:gpu     # the real GPU kernels, in headless Chromium (needs Playwright)
npm run generate     # rewrite kernels/ after changing operators.js or codegen.js
```

To use it on an iPad, host the folder on any static HTTPS host, such as GitHub Pages.

## How it works

| File | Role |
| --- | --- |
| `src/operators.js` | Builds the flux reconstruction matrices in double precision |
| `src/codegen.js` | Turns them into unrolled GPU code with the zeros removed, as PyFR's GiMMiK does |
| `kernels/` | The generated code, checked in |
| `src/gpu.js` | Runs the kernels: interpolate to faces, solve at faces, update |
| `src/cpu.js` | Separate double-precision solver used to check the GPU |
| `src/verify.js` | The convergence check, shared by the tests and the app |
| `src/view.js` | Draws the solution polynomial at every pixel |

Numerics: Gauss-Legendre points, the correction function that makes the scheme equivalent to nodal
discontinuous Galerkin, HLLC fluxes, and five-stage fourth-order Runge-Kutta. The vortex uses the
constants from PyFR's own example. That example uses the simpler Rusanov flux. Here it held
quadratic elements to about order 2.6, and HLLC brought them to 3.2.

## Measured accuracy

Density error after the vortex has moved a quarter of the box, in single precision on Chromium's
software GPU:

| Elements | Grids | Error on the finest | Order (design) |
| --- | --- | --- | --- |
| Quadratic | 16, 32, 64 | 1.0e-5 | 3.18 (3) |
| Cubic | 8, 16, 32 | 5.9e-6 | 4.37 (4) |
| Quartic | 4, 8, 16 | 1.5e-5 | 5.15 (5) |

## Limits worth knowing

- **Rounding.** GPUs here offer 32-bit numbers only. Density error stops improving at about 2e-6,
  so finer grids than those above gain little on the smooth vortex.
- **Coarse shear layers.** With cubic elements at 32 per side, the shear layers grow small extra
  vortices between the two big ones. They vanish at 64 per side, so they are an error of the coarse
  grid and not real flow. The app says so when you pick a coarse grid.
- **Stability.** In the double-precision solver, one long coarse run (quadratic, 12 elements per side)
  blew up at time 9.6 without the filter. With it, the same run was still stable at time 14. The app stops and says so if a run fails.
