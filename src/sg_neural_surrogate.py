"""Neural snapshot surrogate benchmark for SG finite-volume PNP solutions."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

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


def _pack(coefficients):
    return np.concatenate([np.asarray(block).ravel() for block in coefficients])


def _unpack(theta, blocks):
    coefficients = []
    position = 0
    for block in blocks:
        size = 3 * block.n_basis
        coefficients.append(np.asarray(theta[position : position + size]).reshape(3, block.n_basis))
        position += size
    return coefficients


def _snapshot_objective(theta, blocks, method, x_ref, fields):
    coefficients = _unpack(theta, blocks)
    terms = []
    for block, coefficient in zip(blocks, coefficients):
        x_fit = block.x0 + (block.x1 - block.x0) * np.linspace(0.02, 0.98, 90)
        basis = block.basis(x_fit)
        reference = interpolate_reference(x_ref, fields, x_fit)
        terms.extend([basis @ coefficient[field] - reference[field] for field in range(3)])

    for x_boundary in (0.0, 1.0):
        block_index = find_block(blocks, x_boundary)
        basis = blocks[block_index].basis(np.asarray([x_boundary]))
        reference = interpolate_reference(x_ref, fields, np.asarray([x_boundary]))
        terms.extend([40.0 * (basis @ coefficients[block_index][field] - reference[field]) for field in range(3)])

    if len(blocks) > 1:
        for x_interface in (0.18, 0.82):
            left_index = find_block(blocks, x_interface - 1e-10)
            right_index = find_block(blocks, x_interface + 1e-10)
            left_basis = blocks[left_index].basis(np.asarray([x_interface]))
            right_basis = blocks[right_index].basis(np.asarray([x_interface]))
            left_gradient = blocks[left_index].basis_x(np.asarray([x_interface]))
            right_gradient = blocks[right_index].basis_x(np.asarray([x_interface]))
            left_values = np.asarray([(left_basis @ coefficients[left_index][field]).item() for field in range(3)])
            right_values = np.asarray([(right_basis @ coefficients[right_index][field]).item() for field in range(3)])
            left_derivatives = np.asarray([(left_gradient @ coefficients[left_index][field]).item() for field in range(3)])
            right_derivatives = np.asarray([(right_gradient @ coefficients[right_index][field]).item() for field in range(3)])
            terms.append(80.0 * (left_values - right_values))
            if method == "conservative_dd_snapshot":
                left_flux = np.asarray(
                    [
                        -(left_derivatives[1] + left_values[1] * left_derivatives[0]),
                        -(left_derivatives[2] - left_values[2] * left_derivatives[0]),
                    ]
                )
                right_flux = np.asarray(
                    [
                        -(right_derivatives[1] + right_values[1] * right_derivatives[0]),
                        -(right_derivatives[2] - right_values[2] * right_derivatives[0]),
                    ]
                )
                terms.extend([120.0 * (left_flux - right_flux), 30.0 * (left_derivatives[0] - right_derivatives[0])])
    return np.concatenate([np.ravel(term) for term in terms])


def fit_snapshot(method, x_ref, fields, n_features=28, seed=17, ridge=1e-10):
    """Fit SG values and couple only predicted traces at DD interfaces."""

    blocks = make_blocks(method, n_features=n_features, seed=seed)
    initial = []
    for block in blocks:
        x_fit = block.x0 + (block.x1 - block.x0) * np.linspace(0.02, 0.98, 90)
        basis = block.basis(x_fit)
        references = interpolate_reference(x_ref, fields, x_fit)
        normal = basis.T @ basis + ridge * np.eye(basis.shape[1])
        initial.append(np.asarray([np.linalg.solve(normal, basis.T @ reference) for reference in references]))
    tic = perf_counter()
    optimization = least_squares(
        _snapshot_objective,
        _pack(initial),
        args=(blocks, method, x_ref, fields),
        method="trf",
        max_nfev=160,
        ftol=1e-11,
        xtol=1e-11,
        gtol=1e-11,
        x_scale="jac",
    )
    fit_time = perf_counter() - tic
    return blocks, _unpack(optimization.x, blocks), fit_time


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
            out[i, field] = (b @ theta[k][field]).item()
            grad[i, field] = (bx @ theta[k][field]).item()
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
