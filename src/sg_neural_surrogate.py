"""Neural snapshot surrogate benchmark for SG finite-volume PNP solutions."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from .random_feature_pnp import FeatureBlock
from .sg_pnp import PNPCase, sg_fluxes, solve_voltage


METHODS = ["single_snapshot", "dd_value_snapshot", "conservative_dd_snapshot"]


def make_blocks(method, n_features=12, seed=17):
    if method == "single_snapshot":
        bounds = [(0.0, 1.0)]
    else:
        bounds = [(0.0, 0.18), (0.18, 0.82), (0.82, 1.0)]
    return [FeatureBlock.create(a, b, n_features, seed + 101 * i) for i, (a, b) in enumerate(bounds)]


def interpolate_reference(x_ref, fields, x):
    phi = np.interp(x, x_ref, fields["phi"])
    cp = np.interp(x, x_ref, fields["cp"])
    cm = np.interp(x, x_ref, fields["cm"])
    return [phi, cp, cm]


def finite_difference_gradient(x_ref, values):
    return np.gradient(values, x_ref, edge_order=2)


def reference_gradients(x_ref, fields, x):
    return [
        np.interp(x, x_ref, finite_difference_gradient(x_ref, fields["phi"])),
        np.interp(x, x_ref, finite_difference_gradient(x_ref, fields["cp"])),
        np.interp(x, x_ref, finite_difference_gradient(x_ref, fields["cm"])),
    ]


def fit_snapshot(method, x_ref, fields, n_features=28, seed=17, ridge=1e-10):
    blocks = make_blocks(method, n_features=n_features, seed=seed)
    theta = []
    tic = perf_counter()
    for block in blocks:
        rows_by_field = [[], [], []]
        targets = [[], [], []]
        x_fit = block.x0 + (block.x1 - block.x0) * np.linspace(0.02, 0.98, 90)
        b = block.basis(x_fit)
        refs = interpolate_reference(x_ref, fields, x_fit)
        for field in range(3):
            for row in b:
                rows_by_field[field].append(row)
            targets[field].extend(refs[field])

        boundary_points = []
        for xb in [0.0, 1.0, 0.18, 0.82]:
            if block.x0 - 1e-14 <= xb <= block.x1 + 1e-14:
                boundary_points.append(xb)
        if boundary_points:
            xb = np.asarray(sorted(set(boundary_points)))
            bb = block.basis(xb)
            rb = interpolate_reference(x_ref, fields, xb)
            for field in range(3):
                for row in 40.0 * bb:
                    rows_by_field[field].append(row)
                targets[field].extend(40.0 * rb[field])

        if method == "conservative_dd_snapshot":
            derivative_points = []
            for xb in [0.18, 0.82]:
                if abs(block.x0 - xb) < 1e-14 or abs(block.x1 - xb) < 1e-14:
                    derivative_points.append(xb)
            if derivative_points:
                xd = np.asarray(derivative_points)
                bd = block.basis_x(xd)
                gd = reference_gradients(x_ref, fields, xd)
                for field in range(3):
                    for row in 14.0 * bd:
                        rows_by_field[field].append(row)
                    targets[field].extend(14.0 * gd[field])

        block_coef = []
        for field in range(3):
            a = np.vstack(rows_by_field[field])
            rhs = np.asarray(targets[field])
            normal = a.T @ a + ridge * np.eye(a.shape[1])
            block_coef.append(np.linalg.solve(normal, a.T @ rhs))
        theta.append(block_coef)
    fit_time = perf_counter() - tic
    return blocks, theta, fit_time


def find_block(blocks, x):
    for i, block in enumerate(blocks):
        if block.x0 - 1e-12 <= x <= block.x1 + 1e-12:
            return i
    return len(blocks) - 1


def predict(blocks, theta, x):
    x = np.asarray(x)
    out = np.zeros((x.size, 3))
    grad = np.zeros((x.size, 3))
    for i, xx in enumerate(x):
        k = find_block(blocks, float(xx))
        b = blocks[k].basis(np.array([xx]))
        bx = blocks[k].basis_x(np.array([xx]))
        for field in range(3):
            out[i, field] = b @ theta[k][field]
            grad[i, field] = bx @ theta[k][field]
    return out, grad


def interface_diagnostics(blocks, theta, interfaces=(0.18, 0.82)):
    flux_jumps = []
    value_jumps = []
    for x in interfaces:
        kl = find_block(blocks, x - 1e-10)
        kr = find_block(blocks, x + 1e-10)
        vals_l, grad_l = predict([blocks[kl]], [theta[kl]], np.array([x]))
        vals_r, grad_r = predict([blocks[kr]], [theta[kr]], np.array([x]))
        value_jumps.extend(np.abs(vals_l[0] - vals_r[0]).tolist())
        h_dummy = 1.0
        # Continuous analogue of SG drift-diffusion flux.
        jp_l = -(grad_l[0, 1] + vals_l[0, 1] * grad_l[0, 0])
        jm_l = -(grad_l[0, 2] - vals_l[0, 2] * grad_l[0, 0])
        jp_r = -(grad_r[0, 1] + vals_r[0, 1] * grad_r[0, 0])
        jm_r = -(grad_r[0, 2] - vals_r[0, 2] * grad_r[0, 0])
        _ = h_dummy
        flux_jumps.extend([abs(jp_l - jp_r), abs(jm_l - jm_r)])
    return max(value_jumps), max(flux_jumps)


def run_snapshot_case(voltage=4.0, methods=METHODS, seed=17, n_features=28):
    case = PNPCase()
    sg = solve_voltage(case, voltage)
    x_ref = np.linspace(0.0, 1.0, case.n)
    fields = {name: sg[name] for name in ["phi", "cp", "cm"]}
    x_eval = np.linspace(0.0, 1.0, 1201)
    ref_eval = np.column_stack(interpolate_reference(x_ref, fields, x_eval))
    rows = []
    predictions = {}
    for method in methods:
        blocks, theta, fit_time = fit_snapshot(method, x_ref, fields, n_features=n_features, seed=seed)
        pred, grad = predict(blocks, theta, x_eval)
        err = pred - ref_eval
        rel_l2 = np.sqrt(np.sum(err**2, axis=0) / np.sum(ref_eval**2, axis=0))
        linf = np.max(np.abs(err), axis=0)
        value_jump, flux_jump = interface_diagnostics(blocks, theta)
        rows.append(
            {
                "method": method,
                "voltage": voltage,
                "rel_l2_phi": float(rel_l2[0]),
                "rel_l2_cp": float(rel_l2[1]),
                "rel_l2_cm": float(rel_l2[2]),
                "linf_phi": float(linf[0]),
                "linf_cp": float(linf[1]),
                "linf_cm": float(linf[2]),
                "max_value_jump": float(value_jump),
                "max_flux_jump": float(flux_jump),
                "fit_time_s": float(fit_time),
            }
        )
        predictions[method] = {"x": x_eval.tolist(), "phi": pred[:, 0].tolist(), "cp": pred[:, 1].tolist(), "cm": pred[:, 2].tolist()}
    return rows, predictions, {"x": x_eval.tolist(), "phi": ref_eval[:, 0].tolist(), "cp": ref_eval[:, 1].tolist(), "cm": ref_eval[:, 2].tolist()}
