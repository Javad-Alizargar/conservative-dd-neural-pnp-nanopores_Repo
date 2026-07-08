"""Linearized inverse fixed-charge recovery from sparse SG finite-volume I-V data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sg_pnp import currents_for_params, fixed_charge_profile


@dataclass
class InverseSetup:
    true_amplitude: float = -4.0
    true_center: float = 0.34
    true_width: float = 0.11
    debye: float = 0.06
    n: int = 41
    noise_level: float = 0.015
    seed: int = 31


def forward(theta, voltages, setup):
    return currents_for_params(
        voltages,
        charge_amplitude=float(theta[0]),
        charge_center=float(theta[1]),
        charge_width=float(theta[2]),
        n=setup.n,
        debye=setup.debye,
    )


def sensitivity_matrix(theta0, voltages, setup):
    steps = np.asarray([0.20, 0.015, 0.010])
    base = forward(theta0, voltages, setup)
    cols = []
    for j, step in enumerate(steps):
        plus = theta0.copy()
        minus = theta0.copy()
        plus[j] += step
        minus[j] -= step
        if j == 2:
            minus[j] = max(minus[j], 0.04)
        fp = forward(plus, voltages, setup)
        fm = forward(minus, voltages, setup)
        cols.append((fp - fm) / (plus[j] - minus[j]))
    return base, np.column_stack(cols)


def regularized_solve(sens, residual, scale, active, prior_weight=0.15):
    a = sens[:, active] / scale
    b = residual / scale
    reg = prior_weight * np.eye(len(active))
    aug_a = np.vstack([a, reg])
    aug_b = np.concatenate([b, np.zeros(len(active))])
    delta_active, *_ = np.linalg.lstsq(aug_a, aug_b, rcond=None)
    delta = np.zeros(sens.shape[1])
    delta[active] = delta_active
    return delta


def run_inverse_benchmark():
    setup = InverseSetup()
    sparse_voltages = np.asarray([-4.0, -2.0, 2.0, 4.0])
    validation_voltages = np.asarray([-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0])
    theta_true = np.asarray([setup.true_amplitude, setup.true_center, setup.true_width])
    theta_prior = np.asarray([-3.2, 0.42, 0.15])

    clean_sparse = forward(theta_true, sparse_voltages, setup)
    clean_validation = forward(theta_true, validation_voltages, setup)
    rng = np.random.default_rng(setup.seed)
    noise_scale = setup.noise_level * max(np.max(np.abs(clean_sparse)), 1e-12)
    observed_sparse = clean_sparse + rng.normal(0.0, noise_scale, size=clean_sparse.size)

    prior_sparse, sens_sparse = sensitivity_matrix(theta_prior, sparse_voltages, setup)
    prior_validation, sens_validation = sensitivity_matrix(theta_prior, validation_voltages, setup)
    residual_sparse = observed_sparse - prior_sparse

    modes = {
        "amplitude_only": [0],
        "amplitude_center_width": [0, 1, 2],
    }
    rows = []
    curves = {
        "sparse_voltages": sparse_voltages.tolist(),
        "observed_sparse": observed_sparse.tolist(),
        "clean_sparse": clean_sparse.tolist(),
        "validation_voltages": validation_voltages.tolist(),
        "clean_validation": clean_validation.tolist(),
        "prior_validation": prior_validation.tolist(),
    }
    for mode, active in modes.items():
        delta = regularized_solve(sens_sparse, residual_sparse, noise_scale, active)
        theta_hat = theta_prior + delta
        theta_hat[0] = min(max(theta_hat[0], -8.0), -0.5)
        theta_hat[1] = min(max(theta_hat[1], 0.15), 0.75)
        theta_hat[2] = min(max(theta_hat[2], 0.04), 0.25)
        pred_validation = forward(theta_hat, validation_voltages, setup)
        pred_sparse = forward(theta_hat, sparse_voltages, setup)
        param_rel = np.abs(theta_hat - theta_true) / np.maximum(np.abs(theta_true), 1e-12)
        rows.append(
            {
                "mode": mode,
                "amplitude": float(theta_hat[0]),
                "center": float(theta_hat[1]),
                "width": float(theta_hat[2]),
                "relative_error_amplitude": float(param_rel[0]),
                "relative_error_center": float(param_rel[1]),
                "relative_error_width": float(param_rel[2]),
                "current_rmse": float(np.sqrt(np.mean((pred_sparse - observed_sparse) ** 2))),
                "validation_rmse": float(np.sqrt(np.mean((pred_validation - clean_validation) ** 2))),
                "cost": float(np.sum(((pred_sparse - observed_sparse) / noise_scale) ** 2)),
                "nfev": 9,
                "success": True,
            }
        )
        curves[mode] = pred_validation.tolist()

    x = np.linspace(0.0, 1.0, 401)
    curves["charge_x"] = x.tolist()
    curves["true_charge"] = fixed_charge_profile(x, *theta_true).tolist()
    curves["prior_charge"] = fixed_charge_profile(x, *theta_prior).tolist()
    for row in rows:
        curves[f"charge_{row['mode']}"] = fixed_charge_profile(x, row["amplitude"], row["center"], row["width"]).tolist()
    return rows, curves

