"""
Simple inversion: find the single buried cylinder that best explains the data.

This is the "inversion toggle" in the app. Given noisy, terrain-corrected
station data and a KNOWN density contrast, we search for the cylinder
position (x0, z0) and radius R that minimize the least-squares misfit.

Method (Module 9: grid search + linear least squares)
-----------------------------------------------------
For a cylinder, g_z is LINEAR in A = R^2 once (x0, z0) are fixed:

    g_z = A * k(x; x0, z0),  k = 2 G pi drho (z0 - zs) / ((x - x0)^2 + (z0 - zs)^2)

So for every (x0, z0) on a grid, the best A has a one-line closed form
(the 1-parameter normal equation):

    A_best = (k . d) / (k . k)

and we only need to grid-search over the two nonlinear parameters.
A second, finer grid around the best point sharpens the answer.
The full misfit map is returned so the app can show the error surface.
"""

import numpy as np

from .analytic import cylinder_gz


def _misfit_grid(xs, zs, d, drho, x0s, z0s):
    """
    RMS misfit and best A = R^2 for every (x0, z0) pair on a grid.

    Broadcasting shapes: (n_z0, n_x0, n_station).
    """
    X0 = x0s[None, :, None]
    Z0 = z0s[:, None, None]
    # Kernel for R = 1 m, i.e. g_z per unit A
    k = cylinder_gz(xs[None, None, :], zs[None, None, :], X0, Z0, 1.0, drho)
    # Closed-form best A; a radius must be real, so A >= 0
    A = np.sum(k * d, axis=2) / np.sum(k * k, axis=2)
    A = np.maximum(A, 0.0)
    # Root-mean-square misfit between data and the best-fitting cylinder
    rms = np.sqrt(np.mean((d - A[:, :, None] * k) ** 2, axis=2))
    return rms, A


def invert_cylinder(xs, zs, d, drho, z_max, n=60):
    """
    Grid-search inversion for one equivalent cylinder.

    xs, zs : station positions and depths (m)
    d      : observed vertical gravity at the stations (m/s^2)
    drho   : assumed density contrast (kg/m^3), must be non-zero
    z_max  : deepest axis depth to search (m)
    n      : grid points per parameter in the coarse search

    Returns a dict with the best x0, z0, R, the RMS misfit, and the coarse
    misfit map for plotting.
    """
    # The cylinder axis must be below every station (depth is positive down),
    # so start the search 1 m below the deepest station.
    z_lo = max(np.max(zs), 0.0) + 1.0

    # Stage 1: coarse grid over the whole profile and depth range
    x0s = np.linspace(xs.min(), xs.max(), n)
    z0s = np.linspace(z_lo, z_max, n)
    rms, A = _misfit_grid(xs, zs, d, drho, x0s, z0s)
    j, i = np.unravel_index(np.argmin(rms), rms.shape)

    # Stage 2: fine grid spanning one coarse cell on each side of the best
    dx = x0s[1] - x0s[0]
    dz = z0s[1] - z0s[0]
    fx = np.linspace(x0s[i] - dx, x0s[i] + dx, 41)
    fz = np.linspace(max(z0s[j] - dz, z_lo), z0s[j] + dz, 41)
    frms, fA = _misfit_grid(xs, zs, d, drho, fx, fz)
    fj, fi = np.unravel_index(np.argmin(frms), frms.shape)

    return {
        "x0": float(fx[fi]),
        "z0": float(fz[fj]),
        "R": float(np.sqrt(fA[fj, fi])),
        "rms": float(frms[fj, fi]),
        "x0_grid": x0s,
        "z0_grid": z0s,
        "rms_map": rms,
    }
