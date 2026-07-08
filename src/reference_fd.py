"""Traditional finite-difference reference benchmark for manufactured PNP."""

from __future__ import annotations

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from .exact_pnp import exact_fields, manufactured_sources


def second_derivative_matrix(n, h):
    main = -2.0 * np.ones(n)
    off = np.ones(n - 1)
    return diags([off, main, off], offsets=[-1, 0, 1], format="csr") / h**2


def solve_poisson_fd(n=257, debye=0.05, zeta=1.5):
    """Solve the manufactured Poisson equation with second-order finite differences.

    Concentrations are set to their exact manufactured values so this test isolates
    the electrostatic operator and boundary-layer resolution.
    """

    x = np.linspace(0.0, 1.0, n)
    h = x[1] - x[0]
    xi = x[1:-1]
    phi_exact, cp_exact, cm_exact = exact_fields(x, debye, zeta)
    rho_fixed, _, _ = manufactured_sources(xi, debye, zeta)
    _, cp_i, cm_i = exact_fields(xi, debye, zeta)
    rhs = -(rho_fixed + cp_i - cm_i) / (debye**2)

    a = second_derivative_matrix(n - 2, h)
    rhs[0] -= phi_exact[0] / h**2
    rhs[-1] -= phi_exact[-1] / h**2
    phi_i = spsolve(a, rhs)
    phi = phi_exact.copy()
    phi[1:-1] = phi_i
    err = phi - phi_exact
    return {
        "x": x,
        "phi": phi,
        "phi_exact": phi_exact,
        "rel_l2_phi": float(np.sqrt(np.sum(err**2) / np.sum(phi_exact**2))),
        "linf_phi": float(np.max(np.abs(err))),
        "h": float(h),
        "n": int(n),
    }


def convergence_study(ns=(65, 129, 257, 513, 1025), debye_cases=(0.12, 0.08, 0.05, 0.035), zeta=1.5):
    rows = []
    for debye in debye_cases:
        prev = None
        for n in ns:
            sol = solve_poisson_fd(n=n, debye=debye, zeta=zeta)
            order_l2 = np.nan
            order_linf = np.nan
            if prev is not None:
                order_l2 = np.log(prev["rel_l2_phi"] / sol["rel_l2_phi"]) / np.log(prev["h"] / sol["h"])
                order_linf = np.log(prev["linf_phi"] / sol["linf_phi"]) / np.log(prev["h"] / sol["h"])
            rows.append(
                {
                    "debye_ratio": debye,
                    "n": n,
                    "h": sol["h"],
                    "rel_l2_phi": sol["rel_l2_phi"],
                    "linf_phi": sol["linf_phi"],
                    "order_l2": float(order_l2) if np.isfinite(order_l2) else "",
                    "order_linf": float(order_linf) if np.isfinite(order_linf) else "",
                }
            )
            prev = sol
    return rows

