"""
Working example: run the default model without the web interface.

    python examples/run_example.py

Model: one air-filled cave passage, radius 8 m, center 30 m deep, in rock of
density 2700 kg/m^3, flat ground, stations every 10 m along a 400 m line,
2 m grid.

Expected output (values from a run on Python 3.12, numpy 2, scipy 1.1x):
    Peak cave anomaly (FD solver) : about -242.9 uGal
    Peak cave anomaly (analytic)  : -241.5 uGal
    Max |FD - analytic|           : about 1.4 uGal (about 0.6 % of the peak)
    Inverted cylinder (noise 5 uGal): x0 close to 0 m, z0 close to 30 m, R close to 8 m
It also saves examples/example_profile.png.
"""

import os
import sys

import numpy as np

# Make the repository root importable
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from gravsim import run_model, cylinder_gz  # noqa: E402

# Forward model plus inversion with the default parameters
result = run_model({"invert": True})

# Analytic answer at the same stations
xs, zs = result["stations_x"], result["stations_z"]
analytic = cylinder_gz(xs, zs, 0.0, 30.0, 8.0, -2700.0) * 1e8
numeric = result["g_void_ugal"]
err = np.abs(numeric - analytic)

print(f"Grid                          : {result['grid_shape'][1]} x {result['grid_shape'][0]} nodes")
print(f"Peak cave anomaly (FD solver) : {numeric.min():.1f} uGal")
print(f"Peak cave anomaly (analytic)  : {analytic.min():.1f} uGal")
print(f"Max |FD - analytic|           : {err.max():.2f} uGal "
      f"({100 * err.max() / np.abs(analytic).max():.2f} % of the peak)")
inv = result["inversion"]
print(f"Inverted cylinder             : x0 = {inv['x0']:.1f} m, z0 = {inv['z0']:.1f} m, "
      f"R = {inv['R']:.1f} m (true: 0, 30, 8)")
print(f"Detectable at 3 sigma?        : {result['detectable']} (SNR = {result['snr']:.0f})")

# Save a quick figure if matplotlib is available
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(xs, analytic, "k-", label="Analytic cylinder")
    ax.plot(xs, numeric, "o", ms=4, color="tab:orange", label="Finite-difference solver")
    ax.plot(xs, result["g_corrected_ugal"], ".", color="gray", label="With 5 uGal noise")
    ax.set_xlabel("Distance along profile x (m)")
    ax.set_ylabel("g_z (uGal)")
    ax.set_title("Air-filled cave, R = 8 m, center 30 m deep")
    ax.legend()
    ax.grid(alpha=0.3)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_profile.png")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"Saved figure                  : {out}")
except ImportError:
    pass
