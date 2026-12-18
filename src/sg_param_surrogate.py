"""Parametric SG finite-volume surrogate benchmark across voltage."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .sg_pnp import PNPCase, sg_fluxes, solve_voltage


METHODS = ["single_param", "dd_value_param", "conservative_dd_param"]


@dataclass
class ParamBlock:
    x0: float
    x1: float
    wx: np.ndarray
    wv: np.ndarray
    bias: np.ndarray

    @classmethod
    def create(cls, x0, x1, n_features, seed, scale_x=2.5, scale_v=1.5):
        rng = np.random.default_rng(seed)
        return cls(
            x0=x0,
            x1=x1,
            wx=rng.normal(0.0, scale_x, size=n_features),
            wv=rng.normal(0.0, scale_v, size=n_features),
            bias=rng.uniform(-1.0, 1.0, size=n_features),
        )

    @property
    def n_basis(self):
        return self.wx.size + 5

    def local_x(self, x):
        return 2.0 * (np.asarray(x) - self.x0) / (self.x1 - self.x0) - 1.0

    def basis(self, x, voltage):
        x = np.asarray(x)
        v = np.asarray(voltage) / 4.0
        if v.size == 1:
            v = np.full_like(x, v.item())
        t = self.local_x(x)
        z = self.wx[None, :] * t[:, None] + self.wv[None, :] * v[:, None] + self.bias[None, :]
        h = np.tanh(z)
        return np.column_stack([np.ones_like(x), t, v, t * v, v**2, h])

    def basis_x(self, x, voltage):
        x = np.asarray(x)
        v = np.asarray(voltage) / 4.0
        if v.size == 1:
            v = np.full_like(x, v.item())
        dt = 2.0 / (self.x1 - self.x0)
        t = self.local_x(x)
        z = self.wx[None, :] * t[:, None] + self.wv[None, :] * v[:, None] + self.bias[None, :]
        h = np.tanh(z)
        dh_dx = self.wx[None, :] * (1.0 - h**2) * dt
        return np.column_stack([np.zeros_like(x), np.full_like(x, dt), np.zeros_like(x), v * dt, np.zeros_like(x), dh_dx])


def make_blocks(method, n_features=60, seed=23):
    bounds = [(0.0, 1.0)] if method == "single_param" else [(0.0, 0.18), (0.18, 0.82), (0.82, 1.0)]
    return [ParamBlock.create(a, b, n_features, seed + 101 * i) for i, (a, b) in enumerate(bounds)]


def solve_references(voltages):
    case = PNPCase()
    refs = {}
    previous = None
    for voltage in voltages:
        sol = solve_voltage(case, float(voltage), previous=previous)
        x = np.linspace(0.0, 1.0, case.n)
        refs[float(voltage)] = {
            "x": x,
            "phi": sol["phi"],
            "cp": sol["cp"],
            "cm": sol["cm"],
            "current": sol["current"],
        }
        previous = (sol["phi"], sol["cp"], sol["cm"])
    return refs


def interp_field(refs, voltage, x, field):
    ref = refs[float(voltage)]
    return np.interp(x, ref["x"], ref[field])


def interp_grad(refs, voltage, x, field):
    ref = refs[float(voltage)]
    grad = np.gradient(ref[field], ref["x"], edge_order=2)
    return np.interp(x, ref["x"], grad)


def fit_method(method, refs, train_voltages, n_features=60, ridge=1e-10):
    blocks = make_blocks(method, n_features=n_features)
    theta = []
    tic = perf_counter()
    for block in blocks:
        rows_by_field = [[], [], []]
        targets = [[], [], []]
        for voltage in train_voltages:
            x_fit = block.x0 + (block.x1 - block.x0) * np.linspace(0.015, 0.985, 120)
            b = block.basis(x_fit, voltage)
            for field, name in enumerate(["phi", "cp", "cm"]):
                target = interp_field(refs, voltage, x_fit, name)
                for row in b:
                    rows_by_field[field].append(row)
                targets[field].extend(target)

            boundary_points = []
            for xb in [0.0, 1.0, 0.18, 0.82]:
                if block.x0 - 1e-14 <= xb <= block.x1 + 1e-14:
                    boundary_points.append(xb)
            if boundary_points:
                xb = np.asarray(sorted(set(boundary_points)))
                bb = block.basis(xb, voltage)
                for field, name in enumerate(["phi", "cp", "cm"]):
                    target = interp_field(refs, voltage, xb, name)
                    for row in 45.0 * bb:
                        rows_by_field[field].append(row)
                    targets[field].extend(45.0 * target)

            if method == "conservative_dd_param":
                derivative_points = []
                for xb in [0.18, 0.82]:
                    if abs(block.x0 - xb) < 1e-14 or abs(block.x1 - xb) < 1e-14:
                        derivative_points.append(xb)
                if derivative_points:
                    xd = np.asarray(derivative_points)
                    bd = block.basis_x(xd, voltage)
                    for field, name in enumerate(["phi", "cp", "cm"]):
                        target = interp_grad(refs, voltage, xd, name)
                        for row in 16.0 * bd:
                            rows_by_field[field].append(row)
                        targets[field].extend(16.0 * target)

        block_coef = []
        for field in range(3):
            a = np.vstack(rows_by_field[field])
            rhs = np.asarray(targets[field])
            normal = a.T @ a + ridge * np.eye(a.shape[1])
            block_coef.append(np.linalg.solve(normal, a.T @ rhs))
        theta.append(block_coef)
    return blocks, theta, perf_counter() - tic


def find_block(blocks, x):
    for i, block in enumerate(blocks):
        if block.x0 - 1e-12 <= x <= block.x1 + 1e-12:
            return i
    return len(blocks) - 1


def predict(blocks, theta, x, voltage):
    x = np.asarray(x)
    vals = np.zeros((x.size, 3))
    grads = np.zeros((x.size, 3))
    for i, xx in enumerate(x):
        k = find_block(blocks, float(xx))
        b = blocks[k].basis(np.array([xx]), voltage)
        bx = blocks[k].basis_x(np.array([xx]), voltage)
        for field in range(3):
            vals[i, field] = (b @ theta[k][field]).item()
            grads[i, field] = (bx @ theta[k][field]).item()
    return vals, grads


def flux_from_vals(vals, grads):
    jp = -(grads[:, 1] + vals[:, 1] * grads[:, 0])
    jm = -(grads[:, 2] - vals[:, 2] * grads[:, 0])
    return jp, jm


def interface_flux_jump(blocks, theta, voltage, interfaces=(0.18, 0.82)):
    jumps = []
    values = []
    for x in interfaces:
        kl = find_block(blocks, x - 1e-10)
        kr = find_block(blocks, x + 1e-10)
        vl, gl = predict([blocks[kl]], [theta[kl]], np.array([x]), voltage)
        vr, gr = predict([blocks[kr]], [theta[kr]], np.array([x]), voltage)
        jpl, jml = flux_from_vals(vl, gl)
        jpr, jmr = flux_from_vals(vr, gr)
        jumps.extend([abs(jpl[0] - jpr[0]), abs(jml[0] - jmr[0])])
        values.extend(np.abs(vl[0] - vr[0]).tolist())
    return max(jumps) if jumps else 0.0, max(values) if values else 0.0


def run_param_generalization(
    train_voltages=(-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0),
    test_voltages=(-3.5, -1.5, 1.5, 3.5),
):
    all_voltages = sorted(set(train_voltages) | set(test_voltages))
    refs = solve_references(all_voltages)
    rows = []
    predictions = {}
    x_eval = np.linspace(0.0, 1.0, 1201)
    for method in METHODS:
        blocks, theta, fit_time = fit_method(method, refs, train_voltages)
        predictions[method] = {}
        for voltage in test_voltages:
            pred, grad = predict(blocks, theta, x_eval, voltage)
            ref = np.column_stack([interp_field(refs, voltage, x_eval, name) for name in ["phi", "cp", "cm"]])
            err = pred - ref
            rel_l2 = np.sqrt(np.sum(err**2, axis=0) / np.sum(ref**2, axis=0))
            linf = np.max(np.abs(err), axis=0)
            h_eval = x_eval[1] - x_eval[0]
            jp_sg, jm_sg = sg_fluxes(pred[:, 0], pred[:, 1], pred[:, 2], h_eval)
            current_pred = float(np.mean(jp_sg - jm_sg))
            current_ref = refs[float(voltage)]["current"]
            flux_jump, value_jump = interface_flux_jump(blocks, theta, voltage)
            rows.append(
                {
                    "method": method,
                    "voltage": float(voltage),
                    "rel_l2_phi": float(rel_l2[0]),
                    "rel_l2_cp": float(rel_l2[1]),
                    "rel_l2_cm": float(rel_l2[2]),
                    "linf_phi": float(linf[0]),
                    "linf_cp": float(linf[1]),
                    "linf_cm": float(linf[2]),
                    "current_pred": current_pred,
                    "current_ref": float(current_ref),
                    "relative_current_error": float(abs(current_pred - current_ref) / max(abs(current_ref), 1e-14)),
                    "max_flux_jump": float(flux_jump),
                    "max_value_jump": float(value_jump),
                    "fit_time_s": float(fit_time),
                }
            )
            if voltage in (-3.5, 3.5):
                predictions[method][str(voltage)] = {
                    "x": x_eval.tolist(),
                    "phi": pred[:, 0].tolist(),
                    "cp": pred[:, 1].tolist(),
                    "cm": pred[:, 2].tolist(),
                }
    reference = {}
    for voltage in (-3.5, 3.5):
        reference[str(voltage)] = {
            "x": x_eval.tolist(),
            "phi": interp_field(refs, voltage, x_eval, "phi").tolist(),
            "cp": interp_field(refs, voltage, x_eval, "cp").tolist(),
            "cm": interp_field(refs, voltage, x_eval, "cm").tolist(),
        }
    return rows, predictions, reference
