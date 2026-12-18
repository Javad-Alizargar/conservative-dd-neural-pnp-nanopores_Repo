"""Independent axisymmetric Poisson--Nernst--Planck reference in (z,r).

The meridian spans 0 <= z <= 1, 0 <= r <= 0.5 - 0.15 cos(pi*z).
Both end sections have c+ = c- = 1 and phi = V*(0.5-z). The sloped
side wall has zero normal species flux and outward normal potential
derivative g(z) = -0.5 sin(pi*z)^2. The axis has zero boundary measure
in the weighted weak form. No volume sources or fluid motion are present.

Continuous piecewise-affine Galerkin fields use the physical coordinates
of each straight-sided triangle. Connect (i,j) to (i+1,j+1) in each
mapped quadrilateral. For a test function v, the three equations are

  eps^2 int r grad(v).grad(phi) - int r v (c+ - c-) = eps^2 int_wall r g v ds,
  int r grad(v).(grad(c+/-) +/- c+/- grad(phi)) = 0.

The volume terms use exact barycentric moments up to degree three. Wall
data use four-point Gauss--Legendre integration along each line segment.
All three fields are solved simultaneously by Newton iteration on the
free nodes. Only the integrated currents restore the common factor 2*pi.
The species reaction at a Dirichlet end is minus the integrated outward
flux. Axisymmetric charge current in the +z direction is therefore the
cation minus anion reaction at the inlet and its negative at the outlet.
"""

import numpy as np
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import spsolve


def solve(nz, nr, V, *, taper=0.15, wall=-0.5, epsilon=0.18):
    """Return nodal fields (z, eta, component) and total charge currents.

    nz and nr count cells, not nodes. The field order is phi, c+, c-.
    residual is the final unscaled free-equation infinity norm without
    the common 2*pi factor; iterations counts Newton updates.
    """
    if nz < 2 or nr < 1 or abs(taper) >= 0.5 or epsilon <= 0:
        raise ValueError("Invalid mesh, radius, or Debye parameter")
    z_nodes = np.linspace(0.0, 1.0, nz + 1)
    eta = np.linspace(0.0, 1.0, nr + 1)
    radii = 0.5 - taper * np.cos(np.pi * z_nodes)
    z = np.repeat(z_nodes, nr + 1)
    r = (radii[:, None] * eta[None, :]).ravel()
    n = z.size
    nodes = np.arange(n).reshape(nz + 1, nr + 1)
    free = nodes[1:-1].ravel()
    a = nodes[:-1, :-1].ravel()
    b = nodes[1:, :-1].ravel()
    c = nodes[1:, 1:].ravel()
    d = nodes[:-1, 1:].ravel()
    tri = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    zt, rt = z[tri], r[tri]
    twice_area = ((zt[:, 1] - zt[:, 0]) * (rt[:, 2] - rt[:, 0])
                  - (zt[:, 2] - zt[:, 0]) * (rt[:, 1] - rt[:, 0]))
    area = 0.5 * twice_area
    grad_z = (rt[:, [1, 2, 0]] - rt[:, [2, 0, 1]]) / twice_area[:, None]
    grad_r = (zt[:, [2, 0, 1]] - zt[:, [1, 2, 0]]) / twice_area[:, None]
    gram = (grad_z[:, :, None] * grad_z[:, None, :]
            + grad_r[:, :, None] * grad_r[:, None, :])
    rows = np.repeat(tri, 3, axis=1).ravel()
    cols = np.tile(tri, (1, 3)).ravel()

    def assemble(local):
        return coo_matrix((local.ravel(), (rows, cols)), shape=(n, n)).tocsr()

    rsum = rt.sum(axis=1)
    first = area[:, None] * (rsum[:, None] + rt) / 12.0
    second = ((1.0 + np.eye(3)) * area[:, None, None] / 60.0
              * (rsum[:, None, None] + rt[:, :, None] + rt[:, None, :]))
    stiffness = assemble(gram * (area * rsum / 3.0)[:, None, None])
    mass = assemble(second)
    wall_load = np.zeros(n)
    edge = nodes[:, -1]
    ds = np.hypot(np.diff(z_nodes), np.diff(radii))
    xi, weights = np.polynomial.legendre.leggauss(4)
    for t, w in zip(0.5 * (xi + 1.0), 0.5 * weights):
        zq = (1 - t) * z_nodes[:-1] + t * z_nodes[1:]
        rq = (1 - t) * radii[:-1] + t * radii[1:]
        dq = w * ds * rq * wall * np.sin(np.pi * zq)**2
        wall_load[edge[:-1]] += (1 - t) * dq
        wall_load[edge[1:]] += t * dq

    def restricted(mat):
        return mat[free][:, free]

    eps2 = epsilon**2
    k = restricted(stiffness)
    m = restricted(mass)
    fields = np.vstack((V * (0.5 - z), np.ones(n), np.ones(n)))
    for iteration in range(21):
        phi, cp, cm = fields
        # The drift operator is linear in both phi and concentration.
        grad_dot_phi = np.einsum("tij,tj->ti", gram, phi[tri])
        drift = assemble(grad_dot_phi[:, :, None] * first[:, None, :])
        f_phi = eps2 * (stiffness @ phi - wall_load) - mass @ (cp - cm)
        f_plus = stiffness @ cp + drift @ cp
        f_minus = stiffness @ cm - drift @ cm
        residual = np.concatenate((f_phi[free], f_plus[free], f_minus[free]))
        norm = np.max(np.abs(residual))
        if norm < 1e-13:
            break
        if iteration == 20 or not np.isfinite(norm):
            raise RuntimeError(f"P1 Newton solve failed, residual {norm}")

        def weighted_stiffness(concentration):
            moment = np.sum(first * concentration[tri], axis=1)
            return restricted(assemble(gram * moment[:, None, None]))

        h = restricted(drift)
        jac = bmat([[eps2*k, -m, m],
                    [weighted_stiffness(cp), k+h, None],
                    [-weighted_stiffness(cm), None, k-h]], format="csc")
        delta = spsolve(jac, -residual).reshape(3, -1)
        fields[:, free] += delta

    if np.min(fields[1:]) <= 0:
        raise RuntimeError("Nonpositive P1 concentration")
    reaction = 2.0 * np.pi * (f_plus - f_minus)
    inlet = reaction[nodes[0]].sum()
    outlet = -reaction[nodes[-1]].sum()
    return {
        "fields": fields.T.reshape(nz + 1, nr + 1, 3),
        "cation_imbalance": float(2*np.pi*abs(f_plus[nodes[0]].sum()+f_plus[nodes[-1]].sum())),
        "anion_imbalance": float(2*np.pi*abs(f_minus[nodes[0]].sum()+f_minus[nodes[-1]].sum())),
        "current": float(0.5 * (inlet + outlet)),
        "inlet": float(inlet),
        "outlet": float(outlet),
        "residual": float(norm),
        "iterations": iteration,
    }
