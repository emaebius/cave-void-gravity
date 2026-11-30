"""
gravsim: 2D finite-difference gravity forward modeling of cave voids.

Solves Poisson's equation  laplacian(phi) = 4 pi G drho  on an x-z grid and
returns the vertical gravity anomaly g_z = -dphi/dz at surface stations.

Main entry points
-----------------
run_model(params)     -> full forward model + optional inversion (dict of arrays)
solve_potential(...)  -> the finite-difference Poisson solver itself
cylinder_gz(...)      -> analytic solution used for verification
"""

from .model import run_model, DEFAULTS
from .solver import make_grid, solve_potential, vertical_gravity, bilinear, boundary_values
from .geometry import density_contrast, surface_elevation
from .analytic import cylinder_gz
from .inversion import invert_cylinder
from .constants import G, MS2_TO_UGAL

__version__ = "1.0.0"
