"""
Detectability map: which cave sizes and depths stand out above the noise?

Uses the analytic peak anomaly of a buried horizontal cylinder, which sits
directly above the axis (x = x0):

    peak |g_z| = 2 pi G |drho| R^2 / z0

A target is called detectable when its peak is larger than a chosen
multiple of the station noise (3 sigma by default). This is a quick
screening tool, so it uses the closed form rather than running the
full solver for every (R, z0) pair.
"""

import numpy as np

from .constants import G, MS2_TO_UGAL


def peak_anomaly_ugal(R, z0, drho):
    """Peak |g_z| of a cylinder in microGal."""
    return 2 * np.pi * G * abs(drho) * R ** 2 / z0 * MS2_TO_UGAL


def detectability_map(drho, radii, depths):
    """
    Peak anomaly (microGal) on a grid of radii (m) and axis depths (m).

    Returns an array of shape (len(depths), len(radii)). Cells where the
    cylinder would poke above the surface (R >= z0) are set to NaN.
    """
    Rg, Zg = np.meshgrid(radii, depths)
    peak = peak_anomaly_ugal(Rg, Zg, drho)
    peak[Rg >= Zg] = np.nan
    return peak
