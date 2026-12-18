"""Non-manufactured 2D Scharfetter-Gummel finite-volume PNP reference solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from src.sg_pnp import bernoulli


@dataclass
class PNP2DCase:
    nx: int = 27
    ny: int = 17
    debye: float = 0.075
    charge_amplitude: float = -3.2
    charge_center_x: float = 0.34
    charge_center_y: float = 0.50
    charge_width_x: float = 0.13
    charge_width_y: float = 0.26
    wall_charge: float = -0.65
    wall_width: float = 0.075
    c_left: float = 1.0
    c_right: float = 1.0


def grid(case: PNP2DCase):
    x = np.linspace(0.0, 1.0, case.nx)
    y = np.linspace(0.0, 1.0, case.ny)
    return np.meshgrid(x, y, indexing="ij")


def fixed_charge_2d(case: PNP2DCase):
    xx, yy = grid(case)
    pore_charge = case.charge_amplitude * np.exp(
        -((xx - case.charge_center_x) / case.charge_width_x) ** 2
        - ((yy - case.charge_center_y) / case.charge_width_y) ** 2
    )
    wall = case.wall_charge * (
        np.exp(-(yy / case.wall_width) ** 2) + np.exp(-((1.0 - yy) / case.wall_width) ** 2)
    )
    return pore_charge + wall


def _unknown_shape(case: PNP2DCase):
    return case.nx - 2, case.ny


def unpack(y, case: PNP2DCase, voltage):
    mx, ny = _unknown_shape(case)
    n = mx * ny
    phi = np.empty((case.nx, case.ny))
    cp = np.empty((case.nx, case.ny))
    cm = np.empty((case.nx, case.ny))
    phi[0, :] = 0.5 * voltage
    phi[-1, :] = -0.5 * voltage
    cp[0, :] = case.c_left
    cp[-1, :] = case.c_right
    cm[0, :] = case.c_left
    cm[-1, :] = case.c_right
    phi[1:-1, :] = y[:n].reshape(mx, ny)
    cp[1:-1, :] = np.exp(y[n : 2 * n].reshape(mx, ny))
    cm[1:-1, :] = np.exp(y[2 * n : 3 * n].reshape(mx, ny))
    return phi, cp, cm


def initial_guess(case: PNP2DCase, voltage, previous=None):
    mx, ny = _unknown_shape(case)
    if previous is not None:
        phi, cp, cm = previous
    else:
        xx, _ = grid(case)
        rho = fixed_charge_2d(case)
        phi = 0.5 * voltage - voltage * xx
        cp = np.maximum(0.12, 1.0 - 0.22 * rho)
        cm = np.maximum(0.12, 1.0 + 0.14 * rho)
        cp[0, :] = cp[-1, :] = 1.0
        cm[0, :] = cm[-1, :] = 1.0
    return np.concatenate(
        [
            phi[1:-1, :].reshape(mx * ny),
            np.log(cp[1:-1, :]).reshape(mx * ny),
            np.log(cm[1:-1, :]).reshape(mx * ny),
        ]
    )


def sg_edge_fluxes(phi, cp, cm, hx, hy):
    dphix = phi[1:, :] - phi[:-1, :]
    bpx = bernoulli(dphix)
    bmx = bernoulli(-dphix)
    jpx = -(bmx * cp[1:, :] - bpx * cp[:-1, :]) / hx
    jmx = -(bpx * cm[1:, :] - bmx * cm[:-1, :]) / hx

    dphiy = phi[:, 1:] - phi[:, :-1]
    bpy = bernoulli(dphiy)
    bmy = bernoulli(-dphiy)
    jpy = -(bmy * cp[:, 1:] - bpy * cp[:, :-1]) / hy
    jmy = -(bpy * cm[:, 1:] - bmy * cm[:, :-1]) / hy
    return jpx, jmx, jpy, jmy


def cross_section_average(values, axis=-1):
    """Integrate a nodal field across ``0 <= y <= 1`` by trapezoidal weights.

    The wall nodes represent half-height finite volumes, so equal nodal weights
    are inconsistent with the transport balance used by :func:`_divergence`.
    Because the cross-section has unit height, its integral is also its average.
    """

    values = np.asarray(values)
    axis = int(axis)
    if axis < 0:
        axis += values.ndim
    if axis < 0 or axis >= values.ndim:
        raise ValueError(f"axis {axis} is out of bounds for an array with {values.ndim} dimensions")
    n = values.shape[axis]
    if n < 2:
        raise ValueError("cross-section averaging requires at least two y nodes")
    weights = np.ones(n, dtype=float)
    weights[[0, -1]] = 0.5
    shape = [1] * values.ndim
    shape[axis] = n
    return np.sum(values * weights.reshape(shape), axis=axis) / (n - 1)


def _divergence(jx, jy, hx, hy, case: PNP2DCase):
    div = (jx[1:, :] - jx[:-1, :]) / hx
    div[:, 1:-1] += (jy[1:-1, 1:] - jy[1:-1, :-1]) / hy
    # Wall nodes own half-height control volumes. The no-flux wall face is zero,
    # so the remaining interior y-face contribution is divided by hy/2.
    div[:, 0] += 2.0 * jy[1:-1, 0] / hy
    div[:, -1] += -2.0 * jy[1:-1, -1] / hy
    return div


def _poisson_residual(phi, cp, cm, rho, hx, hy, case: PNP2DCase):
    lap = (phi[:-2, :] - 2.0 * phi[1:-1, :] + phi[2:, :]) / hx**2
    lap[:, 1:-1] += (phi[1:-1, :-2] - 2.0 * phi[1:-1, 1:-1] + phi[1:-1, 2:]) / hy**2
    lap[:, 0] += 2.0 * (phi[1:-1, 1] - phi[1:-1, 0]) / hy**2
    lap[:, -1] += 2.0 * (phi[1:-1, -2] - phi[1:-1, -1]) / hy**2
    return -(case.debye**2) * lap - (cp[1:-1, :] - cm[1:-1, :] + rho[1:-1, :])


def residual(y, case: PNP2DCase, voltage):
    hx = 1.0 / (case.nx - 1)
    hy = 1.0 / (case.ny - 1)
    phi, cp, cm = unpack(y, case, voltage)
    jpx, jmx, jpy, jmy = sg_edge_fluxes(phi, cp, cm, hx, hy)
    rho = fixed_charge_2d(case)
    rp = _divergence(jpx, jpy, hx, hy, case)
    rm = _divergence(jmx, jmy, hx, hy, case)
    rphi = _poisson_residual(phi, cp, cm, rho, hx, hy, case)
    scale_transport = 0.12 * max(hx, hy)
    return np.concatenate([scale_transport * rp.ravel(), scale_transport * rm.ravel(), rphi.ravel()])


def solve_voltage_2d(case: PNP2DCase, voltage, previous=None, max_nfev=900):
    hx = 1.0 / (case.nx - 1)
    hy = 1.0 / (case.ny - 1)
    y0 = initial_guess(case, voltage, previous)
    opt = least_squares(
        residual,
        y0,
        args=(case, voltage),
        method="trf",
        max_nfev=max_nfev,
        ftol=2e-9,
        xtol=2e-9,
        gtol=2e-9,
    )
    phi, cp, cm = unpack(opt.x, case, voltage)
    jpx, jmx, jpy, jmy = sg_edge_fluxes(phi, cp, cm, hx, hy)
    current_x = cross_section_average(jpx - jmx, axis=1)
    inlet_current = float(current_x[0])
    outlet_current = float(current_x[-1])
    flux_imbalance = float(np.max(np.abs(current_x - np.mean(current_x))))
    near_wall_transverse_flux_scale = float(
        max(
            np.max(np.abs(jpy[:, 0])),
            np.max(np.abs(jpy[:, -1])),
            np.max(np.abs(jmy[:, 0])),
            np.max(np.abs(jmy[:, -1])),
        )
    )
    res = residual(opt.x, case, voltage)
    return {
        "voltage": float(voltage),
        "current": float(np.mean(current_x)),
        "inlet_current": inlet_current,
        "outlet_current": outlet_current,
        "axial_current_imbalance": flux_imbalance,
        # These are the first/last interior y-edge fluxes; the imposed physical
        # wall flux itself is zero and is not stored as a redundant diagnostic.
        "near_wall_transverse_flux_scale": near_wall_transverse_flux_scale,
        "residual_norm": float(np.linalg.norm(res) / np.sqrt(res.size)),
        "success": bool(opt.success),
        "nfev": int(opt.nfev),
        "phi": phi,
        "cp": cp,
        "cm": cm,
        "rho_fixed": fixed_charge_2d(case),
    }


def voltage_sweep_2d(case: PNP2DCase, voltages):
    rows = []
    states = {}
    previous = None
    for voltage in voltages:
        sol = solve_voltage_2d(case, float(voltage), previous=previous)
        rows.append({k: v for k, v in sol.items() if k not in {"phi", "cp", "cm", "rho_fixed"}})
        states[float(voltage)] = {k: sol[k] for k in ["phi", "cp", "cm", "rho_fixed"]}
        previous = (sol["phi"], sol["cp"], sol["cm"])
    return rows, states
