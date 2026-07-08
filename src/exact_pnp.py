"""Manufactured stiff 1D Poisson--Nernst--Planck benchmark.

The exact fields mimic charged-wall boundary layers in a nanopore. Source terms
are manufactured so the exact solution satisfies a steady PNP system.
"""

from __future__ import annotations

import numpy as np


def sech2(y):
    c = np.cosh(np.clip(y, -60, 60))
    return 1.0 / (c * c)


def exact_fields(x, debye=0.05, zeta=1.5):
    x = np.asarray(x)
    e = debye
    left = np.exp(-x / e)
    right = np.exp(-(1.0 - x) / e)
    phi = zeta * (left + right) + 0.15 * np.sin(2.0 * np.pi * x)
    cp = 1.0 + 0.35 * left + 0.08 * np.sin(np.pi * x) + 0.03 * np.cos(3.0 * np.pi * x)
    cm = 1.0 + 0.28 * right + 0.06 * np.cos(2.0 * np.pi * x) - 0.02 * np.sin(3.0 * np.pi * x)
    return phi, cp, cm


def exact_derivatives(x, debye=0.05, zeta=1.5):
    x = np.asarray(x)
    e = debye
    left = np.exp(-x / e)
    right = np.exp(-(1.0 - x) / e)

    phi = zeta * (left + right) + 0.15 * np.sin(2.0 * np.pi * x)
    phi_x = zeta * (-left / e + right / e) + 0.30 * np.pi * np.cos(2.0 * np.pi * x)
    phi_xx = zeta * (left / e**2 + right / e**2) - 0.60 * np.pi**2 * np.sin(2.0 * np.pi * x)

    cp = 1.0 + 0.35 * left + 0.08 * np.sin(np.pi * x) + 0.03 * np.cos(3.0 * np.pi * x)
    cp_x = -0.35 * left / e + 0.08 * np.pi * np.cos(np.pi * x) - 0.09 * np.pi * np.sin(3.0 * np.pi * x)
    cp_xx = 0.35 * left / e**2 - 0.08 * np.pi**2 * np.sin(np.pi * x) - 0.27 * np.pi**2 * np.cos(3.0 * np.pi * x)

    cm = 1.0 + 0.28 * right + 0.06 * np.cos(2.0 * np.pi * x) - 0.02 * np.sin(3.0 * np.pi * x)
    cm_x = 0.28 * right / e - 0.12 * np.pi * np.sin(2.0 * np.pi * x) - 0.06 * np.pi * np.cos(3.0 * np.pi * x)
    cm_xx = 0.28 * right / e**2 - 0.24 * np.pi**2 * np.cos(2.0 * np.pi * x) + 0.18 * np.pi**2 * np.sin(3.0 * np.pi * x)

    return {
        "phi": phi,
        "phi_x": phi_x,
        "phi_xx": phi_xx,
        "cp": cp,
        "cp_x": cp_x,
        "cp_xx": cp_xx,
        "cm": cm,
        "cm_x": cm_x,
        "cm_xx": cm_xx,
    }


def manufactured_sources(x, debye=0.05, zeta=1.5):
    d = exact_derivatives(x, debye, zeta)
    rho_fixed = -(debye**2) * d["phi_xx"] - (d["cp"] - d["cm"])
    sp = -(d["cp_xx"] + d["cp_x"] * d["phi_x"] + d["cp"] * d["phi_xx"])
    sm = -(d["cm_xx"] - d["cm_x"] * d["phi_x"] - d["cm"] * d["phi_xx"])
    return rho_fixed, sp, sm


def fluxes(phi_x, cp, cp_x, cm, cm_x):
    jp = -(cp_x + cp * phi_x)
    jm = -(cm_x - cm * phi_x)
    return jp, jm

