"""
High-level driver: one function that runs the whole simulation.

run_model(params) takes plain Python values (so it works the same from a
notebook, a script, or the web app) and returns a dict of numpy arrays.

Steps
-----
1. Build the grid around the station profile and the caves.
2. Rasterize caves and topography into density-contrast grids.
3. Solve Poisson's equation for the cave-only and the total models.
4. Compute g_z and sample it at the stations.
5. Add station noise, then (optionally) invert for an equivalent cylinder.
6. Build the detectability map for the chosen density contrast.
"""

import time

import numpy as np

from .constants import MS2_TO_UGAL, FILL_DENSITY
from .geometry import density_contrast, surface_elevation, shape_area_and_centroid
from .solver import make_grid, solve_potential, vertical_gravity, bilinear
from .inversion import invert_cylinder
from .detect import detectability_map
from .analytic import cylinder_gz

# Default parameters. Every key can be overridden by the caller.
DEFAULTS = {
    "rho_rock": 2700.0,          # host rock density, kg/m^3 (limestone ~2650-2710)
    "fill": "air",               # cave fill: "air", "water", or "sediment"
    "caves": [{"type": "circle", "x": 0.0, "z": 30.0, "r": 8.0}],
    "profile_length": 400.0,     # length of the station line, m
    "station_spacing": 10.0,     # distance between gravity stations, m
    "dx": 2.0,                   # grid spacing, m (same in x and z)
    "topo": {"type": "flat"},    # surface shape, see geometry.surface_elevation
    "noise_ugal": 5.0,           # station noise standard deviation, microGal
    "seed": 0,                   # random seed so noise is repeatable
    "bc": "free",                # boundary condition: "free", "monopole", "zero"
    "invert": False,             # run the cylinder inversion?
    "z_bottom": None,            # optional fixed bottom depth of the grid, m
    "nsub": 8,                   # sub-samples per cell side when rasterizing shapes
}


def _deepest_point(caves):
    """Largest depth (m) reached by any cave, used to size the grid."""
    deepest = 0.0
    for c in caves:
        if c["type"] == "circle":
            deepest = max(deepest, c["z"] + c["r"])
        else:
            deepest = max(deepest, max(p[1] for p in c["points"]))
    return deepest


def run_model(params=None):
    """Run the full forward model (and optional inversion). See module docstring."""
    t_start = time.perf_counter()
    p = dict(DEFAULTS)
    p.update(params or {})

    h = float(p["dx"])
    rho_rock = float(p["rho_rock"])
    rho_fill = FILL_DENSITY[p["fill"]] if isinstance(p["fill"], str) else float(p["fill"])
    drho_cave = rho_fill - rho_rock  # contrast of the cave fill vs. rock
    caves = p["caves"]
    topo = p["topo"]

    # --- 1. Grid ----------------------------------------------------------
    # Horizontal: station line plus a margin of 10 cells on each side.
    half = p["profile_length"] / 2
    x_min, x_max = -half - 10 * h, half + 10 * h
    # Vertical: from above the highest topography down to well below the
    # deepest cave (twice its depth, at least 100 m).
    x_probe = np.linspace(x_min, x_max, 400)
    top = max(np.max(surface_elevation(x_probe, topo)), 0.0)
    z_min = -top - 10 * h
    z_max = p["z_bottom"] or max(2 * _deepest_point(caves), 100.0)
    x, z, X, Z = make_grid(x_min, x_max, z_min, z_max, h)

    # --- 2. Density contrast ---------------------------------------------
    drho_void, drho_total = density_contrast(X, Z, h, caves, rho_rock, rho_fill, topo,
                                             nsub=int(p["nsub"]))

    # --- 3. Solve Poisson's equation (one LU factorization, two solves) -----
    t_solve = time.perf_counter()
    phi_void, phi_total = solve_potential(X, Z, h, [drho_void, drho_total], p["bc"])
    solve_seconds = time.perf_counter() - t_solve

    # --- 4. Gravity at the stations -----------------------------------------
    gz_void = vertical_gravity(phi_void, h)
    gz_total = vertical_gravity(phi_total, h)

    xs = np.arange(-half, half + 1e-9, p["station_spacing"])
    # Stations sit on the ground surface: depth = -elevation
    zs = -surface_elevation(xs, topo)
    g_void = bilinear(x, z, gz_void, xs, zs)
    g_total = bilinear(x, z, gz_total, xs, zs)
    g_terrain = g_total - g_void

    # --- 5. Noise and terrain correction -------------------------------------
    rng = np.random.default_rng(p["seed"])
    noise = rng.normal(0.0, p["noise_ugal"] / MS2_TO_UGAL, xs.size)
    g_observed = g_total + noise          # what the gravimeter reads
    g_corrected = g_observed - g_terrain  # after a perfect terrain correction

    inversion = None
    if p["invert"] and drho_cave != 0 and caves:
        inversion = invert_cylinder(xs, zs, g_corrected, drho_cave,
                                    z_max=0.8 * z_max)
        # Predicted data of the best-fit cylinder, and misfits in microGal,
        # so the app can plot them directly
        inversion["g_fit_ugal"] = cylinder_gz(
            xs, zs, inversion["x0"], inversion["z0"], inversion["R"], drho_cave
        ) * MS2_TO_UGAL
        inversion["rms_ugal"] = inversion.pop("rms") * MS2_TO_UGAL
        inversion["rms_map_ugal"] = inversion.pop("rms_map") * MS2_TO_UGAL

    # --- 6. Detectability map and summary numbers ---------------------------
    radii = np.linspace(1, 30, 59)
    depths = np.linspace(5, 200, 79)
    detect = detectability_map(drho_cave, radii, depths)

    peak_void = np.max(np.abs(g_void)) * MS2_TO_UGAL
    noise = float(p["noise_ugal"])
    snr = peak_void / noise if noise > 0 else np.inf

    # Equivalent radius and centroid of each cave, for the detectability plot
    cave_summary = []
    for c in caves:
        area, cx, cz = shape_area_and_centroid(c)
        cave_summary.append({"x": cx, "z": cz, "r_equiv": float(np.sqrt(area / np.pi))})

    return {
        "params": p,
        "drho_cave": drho_cave,
        "x": x, "z": z,
        "surface_z": -surface_elevation(x, topo),  # ground surface depth at each grid x
        "drho_total": drho_total,
        "drho_void": drho_void,
        "gz_void_field_ugal": gz_void * MS2_TO_UGAL,
        "gz_total_field_ugal": gz_total * MS2_TO_UGAL,
        "stations_x": xs,
        "stations_z": zs,
        "g_void_ugal": g_void * MS2_TO_UGAL,
        "g_terrain_ugal": g_terrain * MS2_TO_UGAL,
        "g_observed_ugal": g_observed * MS2_TO_UGAL,
        "g_corrected_ugal": g_corrected * MS2_TO_UGAL,
        "inversion": inversion,
        "detect_radii": radii,
        "detect_depths": depths,
        "detect_peak_ugal": detect,
        "caves_summary": cave_summary,
        "peak_void_ugal": float(peak_void),
        "peak_terrain_ugal": float(np.max(np.abs(g_terrain)) * MS2_TO_UGAL),
        "snr": float(snr),
        "detectable": bool(snr >= 3),
        "grid_shape": X.shape,
        "n_unknowns": int((X.shape[0] - 2) * (X.shape[1] - 2)),
        "solve_seconds": solve_seconds,
        "total_seconds": time.perf_counter() - t_start,
    }
