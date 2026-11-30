# Cave Void Gravity Modeler

**Live app:** https://YOUR-GITHUB-USERNAME.github.io/cave-void-gravity/
**Course:** GPGN 436/536 Geophysical Computing, Colorado School of Mines, Fall 2026
**Author:** Erica (Acire) Maebius

A browser app that answers one practical question: **would a gravity survey actually see this
cave?** A cave passage is missing mass, so gravity over it is slightly lower than over solid
rock. The signal is small (often a few to a few hundred µGal), so before spending time and
money on a microgravity survey it is worth modeling whether the target stands out above
gravimeter noise and terrain effects. My own motivation is the question of whether Manhole Cave
in New Mexico connects to Lechuguilla Cave, where GPR alone cannot see deep enough.

The physics runs as Python (numpy + scipy) inside the browser through
[Pyodide](https://pyodide.org) in a Web Worker. There is no server.

![Example output](examples/example_profile.png)

---

## Geophysical problem and governing PDE

Each cave is treated as a long passage running perpendicular to the survey line (a 2D model).
The gravitational potential $\phi$ (m²/s²) of a density contrast $\Delta\rho$ (kg/m³) satisfies
**Poisson's equation**, an elliptic PDE:

$$\frac{\partial^2 \phi}{\partial x^2} + \frac{\partial^2 \phi}{\partial z^2} = 4\pi G\,\Delta\rho(x,z)$$

A gravimeter measures the downward component of $\mathbf{g} = -\nabla\phi$:

$$g_z = -\frac{\partial \phi}{\partial z}$$

Depth $z$ is positive down. Results are reported in microGal (1 µGal = 10⁻⁸ m/s²).

## Numerical method (where to find it in the code)

| Step | What happens | Code |
|---|---|---|
| Grid | Square cells, Δx = Δz, with z = 0 exactly on a grid row | `gravsim/solver.py: make_grid` |
| Density model | Caves (circles or drawn polygons), fill, and topography painted onto the grid; each cell gets the fraction of its area inside a shape | `gravsim/geometry.py: density_contrast, cell_fraction` |
| Discretization | 5-point finite-difference Laplacian, second-order accurate: $(\phi_{i+1,j}+\phi_{i-1,j}+\phi_{i,j+1}+\phi_{i,j-1}-4\phi_{i,j})/h^2 = 4\pi G\Delta\rho_{i,j}$ | `gravsim/solver.py: laplacian_matrix` (built from Kronecker products of 1D (1, −2, 1) operators) |
| Boundary conditions | Dirichlet values of $\phi$ on the grid edge from the 2D free-space Green's function, $\phi_b = \sum_k 2G\,\Delta\rho_k h^2 \ln r_k$. Monopole and zero edges are also available for comparison | `gravsim/solver.py: boundary_values, boundary_rhs` |
| Solve | Sparse direct solve by LU factorization; one factorization reused for the cave-only and the cave + terrain models | `gravsim/solver.py: solve_potential` |
| Gravity | Centered difference $g_z = -(\phi_{j+1}-\phi_{j-1})/2h$, then bilinear interpolation to stations on the ground surface | `gravsim/solver.py: vertical_gravity, bilinear` |
| Noise, terrain correction | Gaussian station noise; terrain effect removed using the modeled terrain | `gravsim/model.py: run_model` |
| Inversion (optional) | Grid search over cylinder position and depth; best radius from a one-parameter linear least-squares fit; coarse then fine grid | `gravsim/inversion.py` |
| Detectability | Analytic peak of a cylinder, $2\pi G|\Delta\rho|R^2/z_0$, compared with 3σ noise | `gravsim/detect.py` |

There is no time stepping (the problem is steady state), so there are no initial conditions or
time-step limits.

## Using the app

Controls follow the original design sketch: sliders on the left, the cross-section with stations
in the middle.

* **Rock and fill:** host-rock density and whether the cave is air-, water-, or sediment-filled.
* **Caves:** add circular caves, or press **Draw polygon** and click outline points on the
  cross-section, then **Finish polygon**. The sliders move or resize the selected cave.
* **Survey:** station spacing, profile length, and gravimeter noise (σ).
* **Topography:** flat ground, a hill, or a valley. The terrain signal usually dwarfs the cave
  signal, which is why terrain corrections matter.
* **Numerics:** grid size and boundary condition, and which field the cross-section shows
  (density contrast or the $g_z$ field).
* **Inversion:** fits one equivalent cylinder to the noisy, terrain-corrected data and shows
  the misfit surface.

**Outputs:** the cross-section (Δρ in kg/m³ or $g_z$ in µGal, depth in m), the gravity profile in
µGal with the ±3σ noise band, a detectability map (cave radius vs. depth), summary numbers
(peak anomaly, signal-to-noise, detectable or not), and the inversion misfit map.

**What it helps a user understand:** how quickly the anomaly fades with depth (like 1/z in 2D),
how cave size, fill, and rock density trade off, why station spacing must be finer than the cave
depth, how strongly topography masks a cave, and why depth is the hardest parameter to recover.

## Verification

`notebooks/verification.ipynb` (executed, outputs saved) imports the same `gravsim` code and
compares it with the exact anomaly of a buried horizontal cylinder:

$$g_z(x) = \frac{2\pi G\,\Delta\rho\,R^2 z_0}{(x - x_0)^2 + z_0^2}$$

Key results for an air-filled cylinder (R = 8 m, axis 30 m deep, ρ = 2700 kg/m³):

* At Δx = 2 m the maximum error is **1.35 µGal (0.56% of the 241.5 µGal peak)**.
* With the cell-painting (mass) error removed, the solver error converges at **second order**,
  as expected for the 5-point stencil.
* The zero-potential boundary condition is off by about 62 µGal and does not improve with a
  bigger grid; the free-space edge fixes it.
* The inversion recovers x₀ = 0.0 m, z₀ = 29.9 m, R = 8.01 m with no noise.

## Working example with expected results

```bash
python examples/run_example.py
```

Expected output:

```
Grid                          : 221 x 61 nodes
Peak cave anomaly (FD solver) : -242.9 uGal
Peak cave anomaly (analytic)  : -241.5 uGal
Max |FD - analytic|           : 1.35 uGal (0.56 % of the peak)
Inverted cylinder             : x0 = -0.3 m, z0 = 31.0 m, R = 8.1 m (true: 0, 30, 8)
Detectable at 3 sigma?        : True (SNR = 49)
```

The default app settings run the same model, so the live app should show a peak cave anomaly
of about 243 µGal and "Detectable: Yes".

## Repository layout

```
gravsim/                 Python simulation package (no UI code; importable and testable)
  solver.py              grid, 5-point Laplacian, boundary conditions, LU solve, g_z, interpolation
  geometry.py            cave shapes, topography, density-contrast grids
  analytic.py            analytic cylinder solution
  inversion.py           grid-search cylinder inversion
  detect.py              detectability map
  model.py               run_model(): the full workflow used by the app and the notebook
  api.py                 JSON bridge used by the Web Worker
  constants.py           G and unit conversions
web/                     user interface
  index.html, style.css, app.js   page, controls, and Plotly figures
  worker.js              Web Worker: loads Pyodide, numpy, scipy, and gravsim, runs the model
notebooks/
  verification.ipynb     analytical verification (executed)
  build_notebook.py      regenerates the notebook
examples/run_example.py  working example with expected output
tests/test_gravsim.py    automated checks, run before every deploy
.github/workflows/deploy.yml   GitHub Actions deployment to GitHub Pages
```

## Running it yourself

**Simulation and notebook (local Python):**

```bash
pip install -r requirements.txt
python examples/run_example.py
pytest -q tests
jupyter notebook notebooks/verification.ipynb
```

**Web app locally** (needs internet for the Pyodide and Plotly CDNs):

```bash
mkdir -p _site/gravsim && cp web/* _site/ && cp gravsim/*.py _site/gravsim/
python -m http.server 8000 -d _site
# open http://localhost:8000
```

**Deploying:** push to `main`. The workflow runs the tests, copies `web/` and `gravsim/` into one
folder, and publishes it to GitHub Pages. One-time setup: *Settings > Pages > Source: GitHub
Actions*.

## Dependencies and versions

* **Browser:** Pyodide 0.27.8 (falls back to 0.27.7) from the jsDelivr CDN, with its bundled
  `numpy` and `scipy` packages; Plotly.js 2.35.2 from the Plotly CDN. Versions are set at the
  top of `web/worker.js` and in `web/index.html`.
* **Local Python:** see `requirements.txt` (tested with Python 3.12, numpy 2.x, scipy 1.1x,
  matplotlib 3.x).

## Limitations

* **2D model:** caves are infinitely long passages. A short chamber gives a weaker,
  faster-decaying anomaly, so these results are an upper bound for finite caves.
* **Resolution:** a cave needs several grid cells across its radius; use Δx = 1 to 2 m for small caves.
* **Terrain:** modeled only inside the model box, relative to a flat datum; the terrain
  correction is perfect because it uses the same model, which real surveys cannot do.
* **Inversion:** one cylinder with known density contrast; multiple caves give one
  "equivalent" cylinder.
* **Noise:** random and uncorrelated; real data also have drift, tides, and elevation errors.

## AI use and references

See [AI_USE.md](AI_USE.md).

* Blakely, R. J. (1995). *Potential Theory in Gravity and Magnetic Applications*. Cambridge University Press.
* Telford, W. M., Geldart, L. P., & Sheriff, R. E. (1990). *Applied Geophysics* (2nd ed.). Cambridge University Press.
* Jin, G. GPGN 436/536 course notes and notebooks (Modules 2, 3, 4, 7, 9): https://github.com/jinwar/GeophysicsComputing_GPGN436536
* Pyodide: https://pyodide.org · Plotly.js: https://plotly.com/javascript/ · SciPy sparse LU (SuperLU): https://docs.scipy.org
