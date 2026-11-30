"""
Quick automated checks of the simulation code (run with: pytest -q tests).

These run on every deploy. The full verification with plots and a
convergence study is in notebooks/verification.ipynb.
"""

import os
import sys

import numpy as np

# Make the repository root importable when running pytest from anywhere
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gravsim import run_model, cylinder_gz  # noqa: E402
from gravsim.geometry import inside_polygon  # noqa: E402


def analytic_for(result, x0=0.0, z0=30.0, R=8.0, drho=-2700.0):
    """Analytic cylinder anomaly in microGal at the model's stations."""
    return cylinder_gz(result["stations_x"], result["stations_z"], x0, z0, R, drho) * 1e8


def test_cylinder_matches_analytic():
    """Default model (air cave, R = 8 m at 30 m) agrees within 1.5% of the peak."""
    r = run_model({"noise_ugal": 0.0})
    ana = analytic_for(r)
    max_err = np.max(np.abs(r["g_void_ugal"] - ana))
    assert max_err < 0.015 * np.max(np.abs(ana))


def test_error_decreases_with_refinement():
    """Halving the grid spacing reduces the error."""
    errs = []
    for dx in [4.0, 2.0, 1.0]:
        r = run_model({"noise_ugal": 0.0, "dx": dx, "nsub": 16})
        errs.append(np.sqrt(np.mean((r["g_void_ugal"] - analytic_for(r)) ** 2)))
    assert errs[0] > errs[1] > errs[2]


def test_zero_bc_is_worse_than_free_bc():
    """The zero-potential boundary biases the answer; free-space does not."""
    errs = {}
    for bc in ["zero", "free"]:
        r = run_model({"noise_ugal": 0.0, "bc": bc})
        errs[bc] = np.max(np.abs(r["g_void_ugal"] - analytic_for(r)))
    assert errs["zero"] > 5 * errs["free"]


def test_void_gives_negative_anomaly():
    """An air-filled cave is missing mass, so the anomaly is negative."""
    r = run_model({"noise_ugal": 0.0})
    assert r["g_void_ugal"].min() < 0
    assert r["g_void_ugal"].max() <= 1e-6


def test_inversion_recovers_cylinder():
    """With low noise the inversion finds the true depth and radius."""
    r = run_model({"noise_ugal": 1.0, "invert": True})
    inv = r["inversion"]
    assert abs(inv["x0"]) < 2.0
    assert abs(inv["z0"] - 30.0) < 3.0
    assert abs(inv["R"] - 8.0) < 1.0


def test_point_in_polygon():
    """Square from (0,0) to (1,1): center inside, far point outside."""
    sq = [[0, 0], [1, 0], [1, 1], [0, 1]]
    assert inside_polygon(np.array(0.5), np.array(0.5), sq)
    assert not inside_polygon(np.array(2.0), np.array(0.5), sq)
