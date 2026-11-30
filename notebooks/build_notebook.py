"""
Builds notebooks/verification.ipynb from the cells below.

Kept as a script so the notebook text is easy to review and regenerate:
    python notebooks/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/verification.ipynb
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Verification of the cave-void gravity solver

This notebook checks the finite-difference Poisson solver in `gravsim/` against an exact
analytical solution. It imports **the same code the web app runs** (`gravsim.run_model`,
which calls `gravsim.solver`); there is no separate solver for verification.

**What is verified**

1. A single numerical run against the analytic answer (plots and error numbers).
2. How the error changes with grid spacing (convergence study).
3. How the boundary condition on the edge of the grid affects the answer.
4. A short check that the inversion recovers the true cylinder.

The problem is steady state (an elliptic PDE), so there is no time step to refine.
""")

md(r"""
## 1. Test problem and analytical solution

**Governing equation.** The gravitational potential $\phi$ of a density contrast $\Delta\rho$ obeys
Poisson's equation, and the measured anomaly is the downward component of $\mathbf{g} = -\nabla\phi$
(depth $z$ positive down):

$$\frac{\partial^2 \phi}{\partial x^2} + \frac{\partial^2 \phi}{\partial z^2} = 4\pi G\,\Delta\rho(x,z), \qquad g_z = -\frac{\partial \phi}{\partial z}$$

**Test case.** An air-filled cave passage modeled as an infinitely long horizontal cylinder:

| Parameter | Value |
|---|---|
| Rock density | 2700 kg/m³ |
| Fill | air, 0 kg/m³, so $\Delta\rho = -2700$ kg/m³ |
| Radius $R$ | 8 m |
| Axis position $(x_0, z_0)$ | (0 m, 30 m) |
| Surface | flat, stations at $z = 0$ every 10 m from −200 to 200 m |
| Grid | square cells, $\Delta x = \Delta z$, from 10 cells above the surface to 100 m depth |
| Boundary condition | Dirichlet values of $\phi$ on the grid edge (free-space, see Section 4) |

**Analytical solution.** Outside itself, a uniform cylinder acts like a line mass
$\lambda = \pi R^2 \Delta\rho$, whose 2D potential is $\phi = 2G\lambda\ln r$. Differentiating gives the
anomaly at a station at $(x, 0)$:

$$g_z(x) = \frac{2\pi G\,\Delta\rho\,R^2\, z_0}{(x - x_0)^2 + z_0^2}$$

(Telford et al., *Applied Geophysics*; Blakely, *Potential Theory in Gravity and Magnetic Applications*.)
""")

code(r"""
import os, sys, time
import numpy as np
import matplotlib.pyplot as plt

# Import the simulation package from the repository root (one folder up)
sys.path.insert(0, os.path.abspath(".."))
from gravsim import run_model, cylinder_gz, G, MS2_TO_UGAL

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
""")

code(r"""
# Test-case parameters (shared by every run below)
R, X0, Z0 = 8.0, 0.0, 30.0
RHO_ROCK = 2700.0
DRHO = 0.0 - RHO_ROCK          # air fill minus rock

base = {
    "rho_rock": RHO_ROCK,
    "fill": "air",
    "caves": [{"type": "circle", "x": X0, "z": Z0, "r": R}],
    "profile_length": 400.0,
    "station_spacing": 10.0,
    "topo": {"type": "flat"},
    "noise_ugal": 0.0,          # no noise: compare the solver itself
    "bc": "free",
}

def analytic_ugal(result):
    # Exact cylinder anomaly at the model's own station positions, in microGal
    return cylinder_gz(result["stations_x"], result["stations_z"], X0, Z0, R, DRHO) * MS2_TO_UGAL
""")

md(r"""
## 2. One run compared with the analytic solution ($\Delta x = 2$ m)
""")

code(r"""
res = run_model({**base, "dx": 2.0})
xs = res["stations_x"]
num = res["g_void_ugal"]
ana = analytic_ugal(res)
err = num - ana

rms = np.sqrt(np.mean(err**2))
peak = np.max(np.abs(ana))
print(f"Grid: {res['grid_shape'][1]} x {res['grid_shape'][0]} nodes, {res['n_unknowns']} unknowns, "
      f"solved in {res['solve_seconds']:.3f} s")
print(f"Analytic peak        : {ana.min():8.2f} uGal")
print(f"Numerical peak       : {num.min():8.2f} uGal")
print(f"RMS error            : {rms:8.3f} uGal")
print(f"Max error            : {np.max(np.abs(err)):8.3f} uGal = {100*np.max(np.abs(err))/peak:.2f} % of the peak")

fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
a1.plot(xs, ana, "k-", lw=2, label="Analytic cylinder")
a1.plot(xs, num, "o", color="tab:orange", ms=5, label="Finite-difference solver")
a1.set_ylabel("g_z (µGal)")
a1.set_title("Air-filled cylinder, R = 8 m, axis 30 m deep, Δx = 2 m")
a1.legend()
a2.plot(xs, err, "s-", color="tab:blue", ms=3)
a2.axhline(0, color="k", lw=0.8)
a2.set_xlabel("Distance along profile x (m)")
a2.set_ylabel("Numerical − analytic (µGal)")
plt.tight_layout()
plt.show()
""")

md(r"""
The numerical profile sits on the analytic curve. The largest error is directly above the cave,
where the signal is largest, and it falls off with distance like the anomaly itself.
That pattern says the error is mostly a small error in the **total mass** of the modeled cave
(Section 3 confirms this), not a boundary or interpolation problem.
""")

md(r"""
## 3. Convergence with grid spacing

The 5-point stencil and the centered difference for $g_z$ are both second-order accurate, so the
solver error should drop by about 4× each time $\Delta x$ is halved.

There is a second source of error: the round cave has to be painted onto square cells. Each cell
gets the fraction of its area inside the circle, estimated from `nsub × nsub` sample points per
cell. Any error in that fraction changes the cave's mass, and the whole anomaly scales with mass.

To separate the two effects, each run is compared with:

* **total error**: numerical vs. the exact analytic curve, and
* **solver-only error**: numerical vs. the analytic curve rescaled by the mass the grid actually
  contains, $M_{grid} / (\pi R^2 \Delta\rho)$. This removes the rasterization error and leaves the
  finite-difference error.
""")

code(r"""
dxs = [8.0, 4.0, 2.0, 1.0, 0.5]
rows = []
for nsub in [4, 16]:
    for dx in dxs:
        r = run_model({**base, "dx": dx, "nsub": nsub})
        a = analytic_ugal(r)
        # Mass actually on the grid vs. the true mass per unit length
        mass_ratio = r["drho_void"].sum() * dx**2 / (np.pi * R**2 * DRHO)
        e_total = np.sqrt(np.mean((r["g_void_ugal"] - a) ** 2))
        e_solver = np.sqrt(np.mean((r["g_void_ugal"] - a * mass_ratio) ** 2))
        rows.append((nsub, dx, r["n_unknowns"], mass_ratio - 1, e_total, e_solver))

print(f"{'nsub':>4} {'dx (m)':>7} {'unknowns':>9} {'mass error':>11} {'RMS total':>10} {'RMS solver':>11}")
for nsub, dx, n, me, et, es in rows:
    print(f"{nsub:>4} {dx:>7.1f} {n:>9d} {me:>11.2e} {et:>10.4f} {es:>11.4f}")
""")

code(r"""
rows = np.array(rows)
fig, ax = plt.subplots(figsize=(7, 5))
for nsub, style in [(4, "--"), (16, "-")]:
    sel = rows[:, 0] == nsub
    ax.loglog(rows[sel, 1], rows[sel, 4], "o" + style, label=f"Total error, nsub = {nsub:.0f}")
sel = rows[:, 0] == 16
ax.loglog(rows[sel, 1], rows[sel, 5], "ks-", label="Solver-only error (mass corrected)")
# Reference slopes through the coarsest solver-only point
d = np.array(dxs)
ref = rows[sel, 5][0]
ax.loglog(d, ref * (d / d[0]) ** 2, "k:", label="slope 2 (second order)")
ax.loglog(d, ref * (d / d[0]) ** 1, color="gray", ls=":", label="slope 1")
ax.set_xlabel("Grid spacing Δx (m)")
ax.set_ylabel("RMS error at stations (µGal)")
ax.set_title("Grid refinement, R = 8 m cylinder at 30 m")
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()

# Observed order of accuracy between successive grids: p = log2(e(2h) / e(h))
es = rows[sel, 5]
et = rows[sel, 4]
print("Observed order, solver-only :", np.round(np.log2(es[:-1] / es[1:]), 2))
print("Observed order, total       :", np.round(np.log2(et[:-1] / et[1:]), 2))
""")

md(r"""
**Interpretation**

* The **solver-only error** follows the slope-2 line: halving $\Delta x$ cuts it by roughly 3 to 5×
  (observed order between about 1.6 and 2.3, printed above).
  This is the expected second-order accuracy of the 5-point Laplacian and the centered
  difference for $g_z$, so the finite-difference implementation is behaving correctly.
* The **total error** is dominated by the mass error from painting a circle onto square cells.
  With only 4 × 4 samples per cell the mass error shrinks slowly and irregularly, which hides the
  second-order behavior. With 16 × 16 samples the mass error is much smaller and the total error
  tracks the solver error at fine grids. The app uses 8 × 8 as a compromise between speed and accuracy.
* At $\Delta x = 2$ m (the app default) the error is under about 1% of the peak, far below a
  realistic gravimeter noise level of about 5 µGal for this target.
* For a small cave on a coarse grid (for example $R = 8$ m with $\Delta x = 8$ m, one cell per radius)
  the cave is barely resolved and errors of several percent are expected.
""")

md(r"""
## 4. Effect of the boundary condition

A 2D potential grows like $\ln r$ and never reaches zero, so the values of $\phi$ placed on the edge
of the finite grid matter. Three options are implemented in `gravsim.solver.boundary_values`:

* **zero**: $\phi = 0$ on the edge. Simple, but it behaves like a grounded box around the model.
* **monopole**: all anomalous mass treated as one line mass at its center of mass. For a single
  circular cylinder this is exact, because outside itself the cylinder *is* a line mass.
* **free** (app default): the 2D Green's function $2G\,\Delta\rho_k\,\Delta x^2 \ln r_k$ summed over all
  cells, evaluated only on the edge. Works for any shape, several caves, and terrain.

In every case the interior is still solved with the finite-difference matrix.
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 4.5))
ref = None
for bc, color in [("zero", "tab:red"), ("monopole", "tab:green"), ("free", "tab:blue")]:
    r = run_model({**base, "dx": 2.0, "bc": bc})
    a = analytic_ugal(r)
    e = r["g_void_ugal"] - a
    print(f"{bc:>9} BC: RMS error {np.sqrt(np.mean(e**2)):7.3f} uGal, max error {np.max(np.abs(e)):7.3f} uGal")
    ax.plot(r["stations_x"], e, "-", color=color, label=f"{bc} BC")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("Distance along profile x (m)")
ax.set_ylabel("Numerical − analytic (µGal)")
ax.set_title("Error for each boundary condition, Δx = 2 m")
ax.legend()
plt.tight_layout()
plt.show()
""")

code(r"""
# How much does a bigger grid help the zero boundary condition?
# Compare only the stations between -200 and 200 m so every run is judged on the same points.
print(f"{'grid width x depth (m)':>24} {'zero BC max error (uGal)':>26}")
for L, zb in [(400, 100), (800, 200), (1600, 400)]:
    r = run_model({**base, "dx": 4.0, "bc": "zero", "profile_length": L, "z_bottom": zb})
    keep = np.abs(r["stations_x"]) <= 200
    e = (r["g_void_ugal"] - analytic_ugal(r))[keep]
    print(f"{f'{L + 80} x {zb}':>24} {np.max(np.abs(e)):>26.2f}")
""")

md(r"""
**Interpretation.** Forcing $\phi = 0$ on the edge makes the anomaly too weak by tens of µGal.
Making the box wider and deeper does **not** fix it; the error even grows. The true potential does
not decay to zero (it grows like $\ln r$), so the zero edge is wrong everywhere, and the top edge of
the grid always sits only 10 cells above the stations, so the stations keep feeling that wrong edge.
A better edge value is the only real fix.
The monopole and free-space edges give the same small error here, as expected for a single
cylinder. The free-space edge is the default because it stays correct for several caves,
polygons, and terrain, where a single line mass is only an approximation.
""")

md(r"""
## 5. Inversion check

The app can fit one buried cylinder to noisy data (grid search over position and depth, with the
best radius from a one-parameter least-squares fit). The density contrast is assumed known.
""")

code(r"""
print(f"{'noise (uGal)':>12} {'x0 (m)':>8} {'z0 (m)':>8} {'R (m)':>7} {'RMS misfit (uGal)':>18}")
for noise in [0.0, 5.0, 20.0]:
    r = run_model({**base, "dx": 2.0, "noise_ugal": noise, "invert": True, "seed": 1})
    inv = r["inversion"]
    print(f"{noise:>12.1f} {inv['x0']:>8.1f} {inv['z0']:>8.1f} {inv['R']:>7.2f} {inv['rms_ugal']:>18.2f}")
print("True values:         0.0     30.0    8.00")
""")

md(r"""
With no noise the fit lands within about a meter of the truth; the small offset comes from the
same mass and grid errors measured above. As noise grows, depth is the first parameter to
wander, because a deeper, larger cylinder and a shallower, smaller one produce similar curves
once the anomaly's width is blurred by noise.
""")

md(r"""
## 6. Summary: agreement, discrepancies, and limitations

**Agreement.** The finite-difference solution matches the analytic cylinder to within about 1% of
the peak at the default 2 m grid. With the rasterization error removed, the error decreases at
second order, as expected from the 5-point stencil and centered differences.

**Discrepancies.** The remaining error at practical grid sizes comes mainly from representing a
round cave with square cells (a small mass error), not from the PDE solver.
The zero-potential boundary condition introduces a large bias that does not go away with a
bigger grid, so it is kept only for comparison.

**Limitations of the model.**

* **2D assumption.** Each cave is an infinitely long passage perpendicular to the profile. A short
  chamber produces a weaker anomaly that decays faster (like a sphere, $1/r^2$ instead of $1/r$), so
  2D results are an upper bound on what a finite cave would produce.
* **Resolution.** A cave needs several cells across its radius; very small caves need a fine grid.
* **Terrain.** Topography is represented as density contrast relative to a flat datum inside the
  model box. Terrain outside the box is ignored, and the terrain correction in the app is perfect
  because it uses the same model; real terrain corrections carry their own errors.
* **Inversion.** It fits a single cylinder with known density contrast. Several caves, or a wrong
  density, give one "equivalent" cylinder that does not match any real cave.
* **Noise.** Station noise is random and uncorrelated; real surveys also have drift, tides, and
  elevation errors.
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/verification.ipynb")
print("Wrote notebooks/verification.ipynb")
