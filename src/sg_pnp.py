"""Conservative Scharfetter-Gummel finite-volume solver for 1D PNP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


def bernoulli(x):
    x = np.asarray(x)
    out = np.empty_like(x, dtype=float)
    small = np.abs(x) < 1e-6
    xs = x[small]
    out[small] = 1.0 - xs / 2.0 + xs**2 / 12.0 - xs**4 / 720.0
    out[~small] = x[~small] / np.expm1(x[~small])
    return out


def fixed_charge_profile(x, amplitude=-4.0, center=0.34, width=0.11, background=0.0):
    """Asymmetric fixed charge used as a 1D charged-nanopore surrogate."""

    return background + amplitude * np.exp(-((x - center) / width) ** 2)


@dataclass
class PNPCase:
    n: int = 161
    debye: float = 0.06
    charge_amplitude: float = -4.0
    charge_center: float = 0.34
    charge_width: float = 0.11
    c_left: float = 1.0
    c_right: float = 1.0


def unpack(y, case: PNPCase, voltage):
    n = case.n
    phi = np.empty(n)
    cp = np.empty(n)
    cm = np.empty(n)
    phi[0] = 0.5 * voltage
    phi[-1] = -0.5 * voltage
    cp[0] = case.c_left
    cp[-1] = case.c_right
    cm[0] = case.c_left
    cm[-1] = case.c_right
    m = n - 2
    phi[1:-1] = y[:m]
    cp[1:-1] = np.exp(y[m : 2 * m])
    cm[1:-1] = np.exp(y[2 * m : 3 * m])
    return phi, cp, cm


def initial_guess(case: PNPCase, voltage, previous=None):
    n = case.n
    x = np.linspace(0.0, 1.0, n)
    if previous is not None:
        phi, cp, cm = previous
    else:
        phi = np.linspace(0.5 * voltage, -0.5 * voltage, n)
        rho = fixed_charge_profile(x, case.charge_amplitude, case.charge_center, case.charge_width)
        cp = np.maximum(0.08, 1.0 - 0.35 * rho)
        cm = np.maximum(0.08, 1.0 + 0.20 * rho)
        cp[0] = cp[-1] = 1.0
        cm[0] = cm[-1] = 1.0
    return np.concatenate([phi[1:-1], np.log(cp[1:-1]), np.log(cm[1:-1])])


def sg_fluxes(phi, cp, cm, h):
    dphi = phi[1:] - phi[:-1]
    bp = bernoulli(dphi)
    bm = bernoulli(-dphi)
    # Dimensionless Nernst--Planck fluxes for z_+=+1 and z_-=-1:
    #   J_+ = -(dc_+/dx + c_+ dphi/dx),
    #   J_- = -(dc_-/dx - c_- dphi/dx).
    # The Bernoulli factors must therefore be paired with the right/left
    # concentrations in opposite order for the two valences.
    jp = -(bm * cp[1:] - bp * cp[:-1]) / h
    jm = -(bp * cm[1:] - bm * cm[:-1]) / h
    return jp, jm


def residual(y, case: PNPCase, voltage):
    n = case.n
    h = 1.0 / (n - 1)
    x = np.linspace(0.0, 1.0, n)
    phi, cp, cm = unpack(y, case, voltage)
    jp, jm = sg_fluxes(phi, cp, cm, h)
    rho = fixed_charge_profile(x, case.charge_amplitude, case.charge_center, case.charge_width)
    r = []
    r.extend(jp[1:] - jp[:-1])
    r.extend(jm[1:] - jm[:-1])
    poisson = -(case.debye**2) * (phi[:-2] - 2.0 * phi[1:-1] + phi[2:]) / h**2 - (cp[1:-1] - cm[1:-1] + rho[1:-1])
    r.extend(poisson)
    return np.asarray(r)


def solve_voltage(case: PNPCase, voltage, previous=None, max_nfev=1200):
    y0 = initial_guess(case, voltage, previous)
    opt = least_squares(
        residual,
        y0,
        args=(case, voltage),
        method="trf",
        max_nfev=max_nfev,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    phi, cp, cm = unpack(opt.x, case, voltage)
    h = 1.0 / (case.n - 1)
    jp, jm = sg_fluxes(phi, cp, cm, h)
    current = float(np.mean(jp - jm))
    flux_variation = float(max(np.ptp(jp), np.ptp(jm)))
    charge = fixed_charge_profile(np.linspace(0.0, 1.0, case.n), case.charge_amplitude, case.charge_center, case.charge_width)
    return {
        "voltage": float(voltage),
        "current": current,
        "jp_mean": float(np.mean(jp)),
        "jm_mean": float(np.mean(jm)),
        "flux_variation": flux_variation,
        "residual_norm": float(np.linalg.norm(residual(opt.x, case, voltage)) / residual(opt.x, case, voltage).size**0.5),
        "success": bool(opt.success),
        "nfev": int(opt.nfev),
        "phi": phi,
        "cp": cp,
        "cm": cm,
        "rho_fixed": charge,
    }


def voltage_sweep(case: PNPCase, voltages):
    rows = []
    states = {}
    previous = None
    for voltage in voltages:
        sol = solve_voltage(case, float(voltage), previous=previous)
        rows.append({k: v for k, v in sol.items() if k not in {"phi", "cp", "cm", "rho_fixed"}})
        states[float(voltage)] = {k: sol[k] for k in ["phi", "cp", "cm", "rho_fixed"]}
        previous = (sol["phi"], sol["cp"], sol["cm"])
    return rows, states


def currents_for_params(voltages, charge_amplitude=-4.0, charge_center=0.34, charge_width=0.11, n=121, debye=0.06):
    case = PNPCase(
        n=n,
        debye=debye,
        charge_amplitude=charge_amplitude,
        charge_center=charge_center,
        charge_width=charge_width,
    )
    rows, _ = voltage_sweep(case, voltages)
    return np.asarray([row["current"] for row in rows], dtype=float)
