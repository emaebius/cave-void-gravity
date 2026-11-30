"""
Finite-difference solver for the 2D Poisson equation of gravity.

Governing PDE (elliptic)
------------------------
The gravitational potential phi (m^2/s^2) of a density contrast drho (kg/m^3)
obeys Poisson's equation

    d2phi/dx2 + d2phi/dz2 = 4 * pi * G * drho(x, z)

and the gravity anomaly a gravimeter measures is the vertical (downward)
component of g = -grad(phi):

    g_z = -dphi/dz        (z positive down, so g_z > 0 means extra pull down)

Numerical method
----------------
1. Discretize a rectangular x-z grid with equal spacing h in x and z.
2. Replace the Laplacian with the 5-point stencil (2nd-order accurate):

       (phi[i+1,j] + phi[i-1,j] + phi[i,j+1] + phi[i,j-1] - 4 phi[i,j]) / h^2
           = 4 pi G drho[i,j]

3. Put Dirichlet values on the outer edge of the grid (see boundary_values).
4. Assemble one linear equation per interior node into a sparse matrix A and
   solve A phi = b directly with sparse LU factorization (Module 3 / Module 4
   "direct method"). The LU factors are reused for every right-hand side.
5. Differentiate phi with a centered difference in z to get g_z, and
   bilinearly interpolate g_z to the station locations (Module 7).

Array layout: every 2D array is indexed [iz, ix], so rows run in depth and
columns run along the profile. This matches plt.imshow / plotly heatmaps.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .constants import G


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

def make_grid(x_min, x_max, z_min, z_max, h):
    """
    Build a regular grid with spacing h (m) that covers the requested box.

    z = 0 (the datum) is forced to be exactly on a grid row, so stations on
    flat ground sit on grid nodes and need no interpolation.

    Returns 1D node coordinates x, z and 2D coordinate arrays X, Z [iz, ix].
    """
    # Number of cells on each side of x = 0 and z = 0, rounded outward
    ix0, ix1 = int(np.floor(x_min / h)), int(np.ceil(x_max / h))
    iz0, iz1 = int(np.floor(z_min / h)), int(np.ceil(z_max / h))
    x = np.arange(ix0, ix1 + 1) * h
    z = np.arange(iz0, iz1 + 1) * h
    X, Z = np.meshgrid(x, z)  # shapes (nz, nx)
    return x, z, X, Z


# ---------------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------------

def boundary_mask(shape):
    """Boolean [nz, nx] array that is True on the outer edge of the grid."""
    mask = np.zeros(shape, dtype=bool)
    mask[0, :] = mask[-1, :] = True
    mask[:, 0] = mask[:, -1] = True
    return mask


def boundary_values(X, Z, h, drho, bc="free"):
    """
    Dirichlet values of phi on the outer edge of the grid.

    The potential of a 2D mass does NOT go to zero at a finite distance
    (it grows like ln r), so the edge values matter. Three options:

    * "zero"     : phi = 0 on the edge. Simple but wrong; it acts like a
                   grounded box around the model and biases the answer.
                   Kept so the verification notebook can show that error.
    * "monopole" : treat all the anomalous mass as one line mass at its
                   center of mass:  phi = 2 G M ln(r),  M = sum(drho) h^2.
                   Exact for a single circular cylinder, approximate otherwise.
    * "free"     : (default) add up the 2D free-space potential of every
                   non-zero cell:  phi(xb, zb) = sum_k 2 G drho_k h^2 ln(r_k).
                   This is the integral (Green's function) solution evaluated
                   ONLY on the edge nodes; the interior still comes from the PDE.

    Returns an array the size of the grid that is zero away from the edge.
    """
    edge = boundary_mask(X.shape)
    phi_b = np.zeros(X.shape)
    if bc == "zero":
        return phi_b

    # Line mass per unit length (kg/m) carried by each cell
    mass = drho * h * h
    if bc == "monopole":
        M = mass.sum()
        if M == 0:
            return phi_b
        # Center of mass weighted by |mass| so mixed-sign models still land
        # somewhere sensible
        w = np.abs(mass)
        xc = (w * X).sum() / w.sum()
        zc = (w * Z).sum() / w.sum()
        r = np.hypot(X[edge] - xc, Z[edge] - zc)
        phi_b[edge] = 2 * G * M * np.log(r)
        return phi_b

    if bc == "free":
        # Only cells with mass contribute, which keeps this cheap
        src = mass != 0
        xs, zs, ms = X[src], Z[src], mass[src]
        xb, zb = X[edge], Z[edge]
        # Distance from every edge node to every source cell (n_edge x n_src).
        # A cell sitting right on the edge would give r = 0, so distances are
        # floored at half a cell, the typical distance inside the cell.
        r = np.hypot(xb[:, None] - xs[None, :], zb[:, None] - zs[None, :])
        r = np.maximum(r, 0.5 * h)
        phi_b[edge] = 2 * G * (np.log(r) @ ms)
        return phi_b

    raise ValueError(f"Unknown boundary condition: {bc}")


# ---------------------------------------------------------------------------
# Matrix assembly and solve
# ---------------------------------------------------------------------------

def laplacian_matrix(nx, nz, h):
    """
    Sparse 5-point Laplacian for the (nz-2) x (nx-2) interior nodes.

    Interior unknowns are numbered row by row with x changing fastest:
        k = (iz - 1) * (nx - 2) + (ix - 1)

    The 2D Laplacian is the sum of two 1D second-difference operators,
    written with Kronecker products:
        A = kron(I_z, D2_x) + kron(D2_z, I_x)
    where D2 is the tridiagonal (1, -2, 1) / h^2 matrix. Each row of A
    then holds the familiar (1, 1, -4, 1, 1) / h^2 stencil.
    """
    mx, mz = nx - 2, nz - 2

    def d2(m):
        # 1D second difference with Dirichlet ends (neighbors outside are
        # boundary nodes, handled on the right-hand side instead)
        return sp.diags([np.ones(m - 1), -2 * np.ones(m), np.ones(m - 1)],
                        [-1, 0, 1]) / h ** 2

    A = sp.kron(sp.identity(mz), d2(mx)) + sp.kron(d2(mz), sp.identity(mx))
    return A.tocsc()


def boundary_rhs(phi_b, h):
    """
    Contribution of the known edge values to each interior equation.

    For an interior node next to the edge, the stencil reaches a node whose
    phi is already known. That known term moves to the right-hand side.
    Using array slicing (Module 2 vectorization): phi_b is zero everywhere
    except the edge, so only nodes touching the edge get a non-zero value.
    """
    return (phi_b[1:-1, 2:] + phi_b[1:-1, :-2]      # right and left neighbors
            + phi_b[2:, 1:-1] + phi_b[:-2, 1:-1]    # deeper and shallower neighbors
            ) / h ** 2


def solve_potential(X, Z, h, drho_list, bc="free"):
    """
    Solve Poisson's equation for one or more density models on the same grid.

    drho_list : list of [nz, nx] density-contrast arrays (kg/m^3)
    Returns a list of potential arrays phi [nz, nx] in m^2/s^2.

    The matrix A depends only on the grid, so it is factorized ONCE with
    sparse LU and reused for each density model (the benefit of LU from
    Module 3: same physics, different data).
    """
    nz, nx = X.shape
    lu = spla.splu(laplacian_matrix(nx, nz, h))

    results = []
    for drho in drho_list:
        # Known edge values
        phi_b = boundary_values(X, Z, h, drho, bc)
        # Right-hand side for interior nodes: source term minus edge terms
        b = 4 * np.pi * G * drho[1:-1, 1:-1] - boundary_rhs(phi_b, h)
        # Solve and put the interior back inside the full grid
        phi = phi_b.copy()
        phi[1:-1, 1:-1] = lu.solve(b.ravel()).reshape(nz - 2, nx - 2)
        results.append(phi)
    return results


# ---------------------------------------------------------------------------
# From potential to gravity at the stations
# ---------------------------------------------------------------------------

def vertical_gravity(phi, h):
    """
    g_z = -dphi/dz using a 2nd-order centered difference in depth.

    Returns an array the size of phi (m/s^2). The top and bottom rows have
    no neighbor on one side, so they are filled with a one-sided difference;
    stations are never placed there.
    """
    gz = np.empty_like(phi)
    gz[1:-1, :] = -(phi[2:, :] - phi[:-2, :]) / (2 * h)
    gz[0, :] = -(phi[1, :] - phi[0, :]) / h
    gz[-1, :] = -(phi[-1, :] - phi[-2, :]) / h
    return gz


def bilinear(x, z, field, xq, zq):
    """
    Bilinear interpolation of a gridded field at points (xq, zq) (Module 7).

    Needed when stations sit on topography between grid rows.
    x, z are the 1D node coordinates (equally spaced).
    """
    h = x[1] - x[0]
    # Index of the grid cell to the left / above each query point
    ix = np.clip(((xq - x[0]) // h).astype(int), 0, len(x) - 2)
    iz = np.clip(((zq - z[0]) // h).astype(int), 0, len(z) - 2)
    # Fractional position inside that cell, 0 to 1
    tx = (xq - x[ix]) / h
    tz = (zq - z[iz]) / h
    # Weighted average of the four corner values
    return ((1 - tx) * (1 - tz) * field[iz, ix]
            + tx * (1 - tz) * field[iz, ix + 1]
            + (1 - tx) * tz * field[iz + 1, ix]
            + tx * tz * field[iz + 1, ix + 1])
