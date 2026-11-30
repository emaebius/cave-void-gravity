"""
Closed-form gravity anomalies used for verification and for the inversion.

Buried horizontal cylinder (2D)
-------------------------------
An infinitely long horizontal cylinder of radius R with density contrast
drho, whose axis is at (x0, z0), acts outside itself exactly like a line
mass with lambda = pi R^2 drho (kg/m). At a station (x, zs) above it:

    g_z = 2 G lambda (z0 - zs) / ((x - x0)^2 + (z0 - zs)^2)

(z is depth, positive down; see e.g. Telford et al., Applied Geophysics, or
Blakely, Potential Theory in Gravity and Magnetic Applications.)

This is the exact solution of the same Poisson equation the finite-difference
solver discretizes, so it is the natural test case.
"""

import numpy as np

from .constants import G


def cylinder_gz(x, zs, x0, z0, R, drho):
    """
    Vertical gravity (m/s^2) of a buried horizontal cylinder.

    x, zs : station horizontal positions and depths (m); zs < z0
    x0, z0: cylinder axis position and depth (m)
    R     : radius (m)
    drho  : density contrast (kg/m^3), negative for an air-filled void
    """
    dz = z0 - zs
    line_mass = np.pi * R ** 2 * drho
    return 2 * G * line_mass * dz / ((x - x0) ** 2 + dz ** 2)


def cylinder_potential(X, Z, x0, z0, R, drho):
    """
    Potential (m^2/s^2) of the same cylinder, valid OUTSIDE the cylinder:
        phi = 2 G lambda ln(r)
    (defined up to a constant, which does not change gravity).
    Handy for checking boundary values.
    """
    line_mass = np.pi * R ** 2 * drho
    return 2 * G * line_mass * np.log(np.hypot(X - x0, Z - z0))
