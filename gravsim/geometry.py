"""
Geometry: cave shapes, surface topography, and turning them into a density grid.

Coordinate convention used in the whole package
------------------------------------------------
* x is horizontal distance along the profile, in meters.
* z is DEPTH, in meters, positive DOWNWARD (the usual geophysics convention).
  z = 0 is the flat datum. A hill with elevation h sits at z = -h.

Cave shapes are plain dictionaries so they can come straight from the web
interface as JSON:

    {"type": "circle",  "x": 0.0, "z": 30.0, "r": 8.0}
    {"type": "polygon", "points": [[x1, z1], [x2, z2], ...]}

In 2D every shape is really an infinitely long tube running perpendicular to
the profile, which is a good model for a long cave passage.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Inside tests: return True for points (x, z) that are inside a shape
# ---------------------------------------------------------------------------

def inside_circle(x, z, x0, z0, r):
    """True where (x, z) lies inside a circle of radius r centered on (x0, z0)."""
    return (x - x0) ** 2 + (z - z0) ** 2 <= r ** 2


def inside_polygon(x, z, points):
    """
    True where (x, z) lies inside a closed polygon (ray casting / even-odd rule).

    For every polygon edge we ask: does a horizontal ray going to the right
    from the point cross this edge? An odd number of crossings means inside.
    The loop is over EDGES (a handful), and each step is vectorized over all
    points, so this stays fast even for large grids.
    """
    pts = np.asarray(points, dtype=float)
    inside = np.zeros(np.shape(x), dtype=bool)
    n = len(pts)
    for k in range(n):
        # Edge from vertex k to vertex k+1 (wrapping back to the start)
        xa, za = pts[k]
        xb, zb = pts[(k + 1) % n]
        # Does the edge straddle the horizontal line through the point?
        straddles = (za > z) != (zb > z)
        # x position where the edge crosses that horizontal line.
        # The tiny number avoids dividing by zero on horizontal edges
        # (those never straddle anyway, so the value is not used).
        x_cross = xa + (z - za) * (xb - xa) / (zb - za + 1e-300)
        # Count a crossing if it is to the right of the point
        inside ^= straddles & (x < x_cross)
    return inside


def inside_shape(x, z, shape):
    """Dispatch to the right inside test based on the shape type."""
    if shape["type"] == "circle":
        return inside_circle(x, z, shape["x"], shape["z"], shape["r"])
    if shape["type"] == "polygon":
        return inside_polygon(x, z, shape["points"])
    raise ValueError(f"Unknown shape type: {shape['type']}")


def shape_area_and_centroid(shape):
    """
    Exact area (m^2) and centroid (x, z) of a shape.

    Used to report an "equivalent circle" radius for polygons in the
    detectability plot and to compare against the inversion result.
    """
    if shape["type"] == "circle":
        return np.pi * shape["r"] ** 2, shape["x"], shape["z"]
    # Shoelace formula for polygon area and centroid
    p = np.asarray(shape["points"], dtype=float)
    x, z = p[:, 0], p[:, 1]
    x1, z1 = np.roll(x, -1), np.roll(z, -1)
    cross = x * z1 - x1 * z
    a = 0.5 * np.sum(cross)
    cx = np.sum((x + x1) * cross) / (6 * a)
    cz = np.sum((z + z1) * cross) / (6 * a)
    return abs(a), cx, cz


# ---------------------------------------------------------------------------
# Topography: surface elevation h(x) in meters (positive up)
# ---------------------------------------------------------------------------

def surface_elevation(x, topo):
    """
    Surface elevation h(x) in meters, positive UP.

    topo is a dict such as {"type": "hill", "height": 15, "width": 80, "x0": 0}.
    Supported types:
      * "flat"   : h = 0 everywhere
      * "hill"   : Gaussian bump,  h = +height * exp(-((x-x0)/width)^2)
      * "valley" : Gaussian trough, h = -height * exp(-((x-x0)/width)^2)
    A Gaussian shape decays to almost zero at the edges of the model, which
    keeps the finite model domain from cutting off the terrain abruptly.
    """
    x = np.asarray(x, dtype=float)
    if topo is None or topo.get("type", "flat") == "flat":
        return np.zeros_like(x)
    bump = np.exp(-((x - topo.get("x0", 0.0)) / topo["width"]) ** 2)
    if topo["type"] == "hill":
        return topo["height"] * bump
    if topo["type"] == "valley":
        return -topo["height"] * bump
    raise ValueError(f"Unknown topography type: {topo['type']}")


# ---------------------------------------------------------------------------
# Rasterizing: how much of each grid cell is covered by a region?
# ---------------------------------------------------------------------------

def cell_fraction(X, Z, h, inside_fn, nsub=4):
    """
    Fraction (0 to 1) of each grid cell that lies inside a region.

    Each grid node (X, Z) represents a square cell of side h centered on it.
    Instead of a yes/no test at the node (which turns a circle into a jagged
    staircase and changes its mass), we test an nsub x nsub set of sub-points
    spread over the cell and average them. This keeps the total mass of a
    small cave close to the true value, which matters for the convergence
    study in the verification notebook.
    """
    # Sub-point offsets inside one cell, e.g. nsub=4 gives
    # (-0.375, -0.125, 0.125, 0.375) * h
    offsets = ((np.arange(nsub) + 0.5) / nsub - 0.5) * h
    frac = np.zeros(X.shape)
    for dz in offsets:
        for dx in offsets:
            frac += inside_fn(X + dx, Z + dz)
    return frac / nsub ** 2


def density_contrast(X, Z, h, caves, rho_rock, rho_fill, topo=None, nsub=4):
    """
    Build the density-contrast grids (kg/m^3) for the whole model.

    The reference model is a flat half-space of rock below z = 0.
    The real model is rock below the topographic surface, with caves cut
    out of it and filled with material of density rho_fill.

    Returns two grids with the same shape as X:
      drho_void  : contrast from the caves only (what we want to detect)
      drho_total : caves + terrain (what a gravimeter actually feels,
                   before any terrain correction)
    The terrain-only part is simply drho_total - drho_void.
    """
    # Fraction of each cell that is ground (below the topographic surface).
    # Depth z is positive down, so "below the surface" means z > -h(x).
    ground = cell_fraction(X, Z, h, lambda x, z: z > -surface_elevation(x, topo), nsub)

    # Fraction of each cell inside the reference flat half-space (z > 0)
    halfspace = cell_fraction(X, Z, h, lambda x, z: z > 0.0, nsub)

    # Fraction of each cell inside ANY cave (overlapping caves count once)
    cave = cell_fraction(
        X, Z, h,
        lambda x, z: np.any([inside_shape(x, z, s) for s in caves], axis=0)
        if caves else np.zeros(np.shape(x), dtype=bool),
        nsub,
    )

    # Actual density minus reference density, cell by cell:
    #   actual    = rho_rock * ground * (1 - cave) + rho_fill * ground * cave
    #   reference = rho_rock * halfspace
    # (A cave is only filled where it is underground; a cave poking out of
    # the surface would just be open air.)
    actual = rho_rock * ground * (1.0 - cave) + rho_fill * ground * cave
    drho_total = actual - rho_rock * halfspace

    # Cave-only contrast: what the caves change relative to solid ground
    drho_void = (rho_fill - rho_rock) * ground * cave

    return drho_void, drho_total
