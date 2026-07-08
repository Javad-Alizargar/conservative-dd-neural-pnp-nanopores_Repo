"""Compact 2D manufactured PNP-style benchmark for domain decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass
class Fit2D:
    bounds: tuple[float, float]
    centers: np.ndarray
    sigma: float
    coeffs: list[np.ndarray]


def exact_fields(x, y, eps=0.055, zeta=1.2):
    x = np.asarray(x)
    y = np.asarray(y)
    left = np.exp(-x / eps)
    right = np.exp(-(1.0 - x) / eps)
    wall = np.exp(-y / eps) + np.exp(-(1.0 - y) / eps)
    phi = zeta * (0.70 * left + 0.50 * right + 0.45 * wall) + 0.12 * np.sin(2 * np.pi * x) * np.sin(np.pi * y)
    cp = 1.0 + 0.28 * left + 0.10 * np.exp(-y / eps) + 0.04 * np.sin(np.pi * x) * np.cos(2 * np.pi * y)
    cm = 1.0 + 0.24 * right + 0.08 * np.exp(-(1.0 - y) / eps) + 0.035 * np.cos(2 * np.pi * x) * np.sin(np.pi * y)
    return phi, cp, cm


def exact_gradients(x, y, eps=0.055, zeta=1.2):
    x = np.asarray(x)
    y = np.asarray(y)
    left = np.exp(-x / eps)
    right = np.exp(-(1.0 - x) / eps)
    top = np.exp(-(1.0 - y) / eps)
    bottom = np.exp(-y / eps)
    phi_x = zeta * (-0.70 * left / eps + 0.50 * right / eps) + 0.24 * np.pi * np.cos(2 * np.pi * x) * np.sin(np.pi * y)
    phi_y = zeta * (-0.45 * bottom / eps + 0.45 * top / eps) + 0.12 * np.pi * np.sin(2 * np.pi * x) * np.cos(np.pi * y)
    cp_x = -0.28 * left / eps + 0.04 * np.pi * np.cos(np.pi * x) * np.cos(2 * np.pi * y)
    cp_y = -0.10 * bottom / eps - 0.08 * np.pi * np.sin(np.pi * x) * np.sin(2 * np.pi * y)
    cm_x = 0.24 * right / eps - 0.07 * np.pi * np.sin(2 * np.pi * x) * np.sin(np.pi * y)
    cm_y = 0.08 * top / eps + 0.035 * np.pi * np.cos(2 * np.pi * x) * np.cos(np.pi * y)
    return phi_x, phi_y, cp_x, cp_y, cm_x, cm_y


def flux_x(phi_x, cp, cp_x, cm, cm_x):
    jp = -(cp_x + cp * phi_x)
    jm = -(cm_x - cm * phi_x)
    return jp, jm


def make_centers(x0, x1, nx=9, ny=9):
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(0.0, 1.0, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel()])


def features(x, y, centers, sigma):
    x = np.asarray(x)
    y = np.asarray(y)
    dx = x[:, None] - centers[None, :, 0]
    dy = y[:, None] - centers[None, :, 1]
    rbf = np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
    poly = np.column_stack([np.ones_like(x), x, y, x * y, x * x, y * y])
    return np.column_stack([poly, rbf])


def features_x(x, y, centers, sigma):
    x = np.asarray(x)
    y = np.asarray(y)
    dx = x[:, None] - centers[None, :, 0]
    dy = y[:, None] - centers[None, :, 1]
    rbf = np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
    rbf_x = -(dx / (sigma * sigma)) * rbf
    poly_x = np.column_stack([np.zeros_like(x), np.ones_like(x), np.zeros_like(x), y, 2 * x, np.zeros_like(x)])
    return np.column_stack([poly_x, rbf_x])


def fit_block(x0, x1, conservative=False, seed=0):
    rng = np.random.default_rng(seed)
    centers = make_centers(x0, x1, nx=10 if x1 - x0 > 0.5 else 7, ny=9)
    sigma = 0.18 * (x1 - x0 + 0.25)
    xs = x0 + (x1 - x0) * rng.random(900)
    ys = rng.random(900)
    base_rows = features(xs, ys, centers, sigma)
    rows_by_field = [[row for row in base_rows] for _ in range(3)]
    targets = [list(v) for v in exact_fields(xs, ys)]
    # Boundary/interface value anchors.
    anchor_x = []
    for xb in [0.0, 1.0, 0.25, 0.75]:
        if x0 - 1e-12 <= xb <= x1 + 1e-12:
            anchor_x.append(xb)
    if anchor_x:
        yy = np.linspace(0.0, 1.0, 80)
        xx = np.repeat(np.asarray(anchor_x), yy.size)
        yy = np.tile(yy, len(anchor_x))
        anchor_rows = 35.0 * features(xx, yy, centers, sigma)
        vals = exact_fields(xx, yy)
        for j in range(3):
            rows_by_field[j].extend([row for row in anchor_rows])
            targets[j].extend(35.0 * vals[j])
    if conservative:
        grad_x = []
        for xb in [0.25, 0.75]:
            if abs(x0 - xb) < 1e-12 or abs(x1 - xb) < 1e-12:
                grad_x.append(xb)
        if grad_x:
            yy = np.linspace(0.0, 1.0, 100)
            xx = np.repeat(np.asarray(grad_x), yy.size)
            yy = np.tile(yy, len(grad_x))
            gx = features_x(xx, yy, centers, sigma)
            grads = exact_gradients(xx, yy)
            grad_targets = [grads[0], grads[2], grads[4]]
            for j in range(3):
                rows_by_field[j].extend([row for row in 16.0 * gx])
                targets[j].extend(16.0 * grad_targets[j])
    coeffs = []
    for j in range(3):
        a = np.vstack(rows_by_field[j])
        normal = a.T @ a + 1e-10 * np.eye(a.shape[1])
        b = np.asarray(targets[j])
        coeffs.append(np.linalg.solve(normal, a.T @ b))
    return Fit2D((x0, x1), centers, sigma, coeffs)


def predict_block(fit, x, y):
    a = features(x, y, fit.centers, fit.sigma)
    ax = features_x(x, y, fit.centers, fit.sigma)
    vals = np.column_stack([a @ c for c in fit.coeffs])
    grads_x = np.column_stack([ax @ c for c in fit.coeffs])
    return vals, grads_x


def find_fit(fits, x):
    for fit in fits:
        if fit.bounds[0] - 1e-12 <= x <= fit.bounds[1] + 1e-12:
            return fit
    return fits[-1]


def predict(fits, x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    vals = np.zeros((x.size, 3))
    gx = np.zeros((x.size, 3))
    for i, (xx, yy) in enumerate(zip(x, y)):
        fit = find_fit(fits, float(xx))
        v, g = predict_block(fit, np.array([xx]), np.array([yy]))
        vals[i] = v[0]
        gx[i] = g[0]
    return vals, gx


def train_method(method, seed=0):
    tic = perf_counter()
    if method == "single_2d":
        fits = [fit_block(0.0, 1.0, conservative=False, seed=seed)]
    elif method == "dd_value_2d":
        fits = [fit_block(0.0, 0.25, False, seed), fit_block(0.25, 0.75, False, seed + 11), fit_block(0.75, 1.0, False, seed + 22)]
    elif method == "conservative_dd_2d":
        fits = [fit_block(0.0, 0.25, True, seed), fit_block(0.25, 0.75, True, seed + 11), fit_block(0.75, 1.0, True, seed + 22)]
    else:
        raise ValueError(method)
    return fits, perf_counter() - tic


def evaluate_method(method, seed=0):
    fits, fit_time = train_method(method, seed)
    gx = np.linspace(0, 1, 141)
    gy = np.linspace(0, 1, 101)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    x = xx.ravel()
    y = yy.ravel()
    pred, grad_x = predict(fits, x, y)
    exact = np.column_stack(exact_fields(x, y))
    err = pred - exact
    rel_l2 = np.sqrt(np.sum(err**2, axis=0) / np.sum(exact**2, axis=0))
    linf = np.max(np.abs(err), axis=0)
    flux_jump, value_jump = interface_diagnostics(fits)
    return {
        "method": method,
        "max_rel_l2": float(np.max(rel_l2)),
        "rel_l2_phi": float(rel_l2[0]),
        "rel_l2_cp": float(rel_l2[1]),
        "rel_l2_cm": float(rel_l2[2]),
        "max_linf": float(np.max(linf)),
        "max_flux_jump": float(flux_jump),
        "max_value_jump": float(value_jump),
        "fit_time_s": float(fit_time),
    }, fits


def interface_diagnostics(fits):
    jumps = []
    values = []
    for xb in [0.25, 0.75]:
        yy = np.linspace(0.0, 1.0, 201)
        left_fit = find_fit(fits, xb - 1e-10)
        right_fit = find_fit(fits, xb + 1e-10)
        vl, gl = predict_block(left_fit, np.full_like(yy, xb), yy)
        vr, gr = predict_block(right_fit, np.full_like(yy, xb), yy)
        jpl, jml = flux_x(gl[:, 0], vl[:, 1], gl[:, 1], vl[:, 2], gl[:, 2])
        jpr, jmr = flux_x(gr[:, 0], vr[:, 1], gr[:, 1], vr[:, 2], gr[:, 2])
        jumps.extend([np.max(np.abs(jpl - jpr)), np.max(np.abs(jml - jmr))])
        values.append(np.max(np.abs(vl - vr)))
    return max(jumps) if jumps else 0.0, max(values) if values else 0.0
