"""Residual-trained 2D neural PNP benchmark with conservative DD interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from src.sg_pnp_2d import PNP2DCase, cross_section_average, fixed_charge_2d, grid


@dataclass
class Block2D:
    x0: float
    x1: float
    centers: np.ndarray
    sigma: float
    nfeat: int


@dataclass
class NeuralPNP2DResult:
    method: str
    blocks: list[Block2D]
    coeffs: list[np.ndarray]
    voltage: float
    train_time_s: float
    nfev: int
    n_residuals: int
    cost: float
    success: bool


def fixed_charge_eval(x, y, case: PNP2DCase):
    pore = case.charge_amplitude * np.exp(
        -((x - case.charge_center_x) / case.charge_width_x) ** 2
        - ((y - case.charge_center_y) / case.charge_width_y) ** 2
    )
    wall = case.wall_charge * (
        np.exp(-(y / case.wall_width) ** 2) + np.exp(-((1.0 - y) / case.wall_width) ** 2)
    )
    return pore + wall


def make_centers(x0, x1, nx=5, ny=5):
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(0.0, 1.0, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    centers = np.column_stack([xx.ravel(), yy.ravel()])
    special = []
    for xspecial in [0.28, 0.34, 0.40]:
        if x0 - 1e-12 <= xspecial <= x1 + 1e-12:
            for yspecial in [0.36, 0.50, 0.64, 0.06, 0.94]:
                special.append([xspecial, yspecial])
    for xspecial in np.linspace(x0, x1, max(3, nx // 2)):
        special.extend([[xspecial, 0.04], [xspecial, 0.96]])
    if special:
        centers = np.vstack([centers, np.asarray(special)])
    return centers


def make_block(x0, x1, nx=5, ny=5):
    centers = make_centers(x0, x1, nx=nx, ny=ny)
    sigma = 0.22 * (x1 - x0 + 0.28)
    return Block2D(x0, x1, centers, sigma, centers.shape[0] + 6)


def features_all(x, y, block: Block2D):
    x = np.asarray(x)
    y = np.asarray(y)
    dx = x[:, None] - block.centers[None, :, 0]
    dy = y[:, None] - block.centers[None, :, 1]
    s2 = block.sigma**2
    rbf = np.exp(-(dx * dx + dy * dy) / (2.0 * s2))
    poly = np.column_stack([np.ones_like(x), x, y, x * y, x * x, y * y])
    feat = np.column_stack([poly, rbf])

    poly_x = np.column_stack([np.zeros_like(x), np.ones_like(x), np.zeros_like(x), y, 2.0 * x, np.zeros_like(x)])
    poly_y = np.column_stack([np.zeros_like(x), np.zeros_like(x), np.ones_like(x), x, np.zeros_like(x), 2.0 * y])
    rbf_x = -(dx / s2) * rbf
    rbf_y = -(dy / s2) * rbf
    feat_x = np.column_stack([poly_x, rbf_x])
    feat_y = np.column_stack([poly_y, rbf_y])

    poly_xx = np.column_stack([np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), 2.0 * np.ones_like(x), np.zeros_like(x)])
    poly_yy = np.column_stack([np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), 2.0 * np.ones_like(x)])
    rbf_xx = ((dx * dx / s2**2) - 1.0 / s2) * rbf
    rbf_yy = ((dy * dy / s2**2) - 1.0 / s2) * rbf
    feat_xx = np.column_stack([poly_xx, rbf_xx])
    feat_yy = np.column_stack([poly_yy, rbf_yy])
    return feat, feat_x, feat_y, feat_xx, feat_yy


def block_layout(method):
    if method == "single_2d_residual":
        return [make_block(0.0, 1.0, nx=9, ny=7)]
    return [make_block(0.0, 0.33, nx=7, ny=6), make_block(0.33, 0.67, nx=7, ny=6), make_block(0.67, 1.0, nx=7, ny=6)]


def unpack_coeffs(theta, blocks):
    coeffs = []
    pos = 0
    for block in blocks:
        n = 3 * block.nfeat
        coeffs.append(theta[pos : pos + n].reshape(3, block.nfeat))
        pos += n
    return coeffs


def eval_block(block, coeff, x, y):
    feat, fx, fy, fxx, fyy = features_all(x, y, block)
    raw = np.column_stack([feat @ coeff[j] for j in range(3)])
    raw_x = np.column_stack([fx @ coeff[j] for j in range(3)])
    raw_y = np.column_stack([fy @ coeff[j] for j in range(3)])
    raw_xx = np.column_stack([fxx @ coeff[j] for j in range(3)])
    raw_yy = np.column_stack([fyy @ coeff[j] for j in range(3)])
    phi = raw[:, 0]
    log_concentrations = raw[:, 1:]
    if np.any(np.abs(log_concentrations) >= 5.0):
        raise FloatingPointError("log-concentration guard reached; residual derivatives would be inconsistent")
    up = raw[:, 1]
    um = raw[:, 2]
    cp = np.exp(up)
    cm = np.exp(um)
    vals = {"phi": phi, "up": up, "um": um, "cp": cp, "cm": cm}
    ders = {
        "phi_x": raw_x[:, 0],
        "phi_y": raw_y[:, 0],
        "phi_lap": raw_xx[:, 0] + raw_yy[:, 0],
        "up_x": raw_x[:, 1],
        "up_y": raw_y[:, 1],
        "up_lap": raw_xx[:, 1] + raw_yy[:, 1],
        "um_x": raw_x[:, 2],
        "um_y": raw_y[:, 2],
        "um_lap": raw_xx[:, 2] + raw_yy[:, 2],
    }
    return vals, ders


def fluxes(vals, ders):
    # cp and cm denote the positive- and negative-valence concentrations.
    # With cp=exp(up) and cm=exp(um), the nondimensional fluxes are
    # J_+ = -cp (grad(up) + grad(phi)) and
    # J_- = -cm (grad(um) - grad(phi)).
    jpx = -vals["cp"] * (ders["up_x"] + ders["phi_x"])
    jpy = -vals["cp"] * (ders["up_y"] + ders["phi_y"])
    jmx = -vals["cm"] * (ders["um_x"] - ders["phi_x"])
    jmy = -vals["cm"] * (ders["um_y"] - ders["phi_y"])
    return jpx, jpy, jmx, jmy


def pde_residual(vals, ders, x, y, case):
    cp = vals["cp"]
    cm = vals["cm"]
    divp = -cp * (
        ders["up_x"] * (ders["up_x"] + ders["phi_x"])
        + ders["up_y"] * (ders["up_y"] + ders["phi_y"])
        + ders["up_lap"]
        + ders["phi_lap"]
    )
    divm = -cm * (
        ders["um_x"] * (ders["um_x"] - ders["phi_x"])
        + ders["um_y"] * (ders["um_y"] - ders["phi_y"])
        + ders["um_lap"]
        - ders["phi_lap"]
    )
    poisson = -(case.debye**2) * ders["phi_lap"] - (cp - cm + fixed_charge_eval(x, y, case))
    return divp, divm, poisson


def initial_theta(blocks, case, voltage):
    pieces = []
    for block in blocks:
        rng_x = np.linspace(block.x0, block.x1, 16)
        rng_y = np.linspace(0.0, 1.0, 12)
        xx, yy = np.meshgrid(rng_x, rng_y, indexing="ij")
        x = xx.ravel()
        y = yy.ravel()
        rho = fixed_charge_eval(x, y, case)
        phi0 = 0.5 * voltage - voltage * x
        up0 = np.log(np.maximum(0.15, 1.0 - 0.18 * rho))
        um0 = np.log(np.maximum(0.15, 1.0 + 0.12 * rho))
        feat = features_all(x, y, block)[0]
        coeff = []
        for target in [phi0, up0, um0]:
            normal = feat.T @ feat + 1e-8 * np.eye(feat.shape[1])
            coeff.append(np.linalg.solve(normal, feat.T @ target))
        pieces.append(np.asarray(coeff).ravel())
    return np.concatenate(pieces)


def sample_points(block: Block2D, n, seed):
    rng = np.random.default_rng(seed)
    x = block.x0 + (block.x1 - block.x0) * rng.random(n)
    y = 0.05 + 0.90 * rng.random(n)
    return x, y


def residual(theta, blocks, method, case, voltage, samples):
    coeffs = unpack_coeffs(theta, blocks)
    terms = []
    for block, coeff, (x, y) in zip(blocks, coeffs, samples):
        vals, ders = eval_block(block, coeff, x, y)
        rp, rm, rphi = pde_residual(vals, ders, x, y, case)
        terms.extend([0.040 * rp, 0.040 * rm, rphi])

        # Reservoir boundary conditions when the block touches x-boundaries.
        yy = np.linspace(0.0, 1.0, 28)
        if abs(block.x0) < 1e-12:
            xb = np.zeros_like(yy)
            bvals, _ = eval_block(block, coeff, xb, yy)
            terms.extend([18.0 * (bvals["phi"] - 0.5 * voltage), 12.0 * (bvals["up"] - np.log(case.c_left)), 12.0 * (bvals["um"] - np.log(case.c_left))])
        if abs(block.x1 - 1.0) < 1e-12:
            xb = np.ones_like(yy)
            bvals, _ = eval_block(block, coeff, xb, yy)
            terms.extend([18.0 * (bvals["phi"] + 0.5 * voltage), 12.0 * (bvals["up"] - np.log(case.c_right)), 12.0 * (bvals["um"] - np.log(case.c_right))])

        # Wall no-flux and electrostatic insulation.
        wx = np.linspace(block.x0, block.x1, 28)
        for ywall in [0.0, 1.0]:
            wy = np.full_like(wx, ywall)
            wvals, wders = eval_block(block, coeff, wx, wy)
            _, jpy, _, jmy = fluxes(wvals, wders)
            terms.extend([3.0 * jpy, 3.0 * jmy, 2.0 * wders["phi_y"]])

    if len(blocks) > 1:
        yy = np.linspace(0.03, 0.97, 35)
        for i in range(len(blocks) - 1):
            xb = np.full_like(yy, blocks[i].x1)
            left_vals, left_ders = eval_block(blocks[i], coeffs[i], xb, yy)
            right_vals, right_ders = eval_block(blocks[i + 1], coeffs[i + 1], xb, yy)
            terms.extend(
                [
                    14.0 * (left_vals["phi"] - right_vals["phi"]),
                    8.0 * (left_vals["up"] - right_vals["up"]),
                    8.0 * (left_vals["um"] - right_vals["um"]),
                ]
            )
            if method in {"dd_partial_2d_residual", "dd_conservative_2d_residual"}:
                terms.append(4.0 * (left_ders["phi_x"] - right_ders["phi_x"]))
            if method == "dd_conservative_2d_residual":
                ljpx, _, ljmx, _ = fluxes(left_vals, left_ders)
                rjpx, _, rjmx, _ = fluxes(right_vals, right_ders)
                terms.extend([5.0 * (ljpx - rjpx), 5.0 * (ljmx - rjmx)])
    return np.concatenate([np.ravel(t) for t in terms])


def residual_benchmark_case():
    """Smoother non-manufactured 2D case for first residual-trained neural solve."""

    return PNP2DCase(
        nx=27,
        ny=17,
        debye=0.18,
        charge_amplitude=-0.85,
        charge_width_x=0.22,
        charge_width_y=0.38,
        wall_charge=-0.15,
        wall_width=0.09,
    )


def train_residual_pnp_2d(method, case=None, voltage=1.0, seed=41, max_nfev=340, sample_scale=1.0):
    case = case or residual_benchmark_case()
    blocks = block_layout(method)
    base_n = 115 if len(blocks) > 1 else 260
    samples = [sample_points(block, max(36, int(base_n * sample_scale)), seed + 17 * i) for i, block in enumerate(blocks)]
    theta0 = initial_theta(blocks, case, voltage)
    tic = perf_counter()
    opt = least_squares(
        residual,
        theta0,
        args=(blocks, method, case, voltage, samples),
        method="trf",
        max_nfev=max_nfev,
        ftol=5e-8,
        xtol=5e-8,
        gtol=5e-8,
        x_scale="jac",
    )
    train_time = perf_counter() - tic
    return NeuralPNP2DResult(
        method,
        blocks,
        unpack_coeffs(opt.x, blocks),
        voltage,
        train_time,
        int(opt.nfev),
        int(opt.fun.size),
        float(opt.cost),
        bool(opt.success),
    )


def find_block(result: NeuralPNP2DResult, x):
    for i, block in enumerate(result.blocks):
        if block.x0 - 1e-12 <= x <= block.x1 + 1e-12:
            return block, result.coeffs[i]
    return result.blocks[-1], result.coeffs[-1]


def predict_result(result: NeuralPNP2DResult, x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    vals_out = np.zeros((x.size, 3))
    flux_out = np.zeros((x.size, 4))
    for i, (xx, yy) in enumerate(zip(x, y)):
        block, coeff = find_block(result, float(xx))
        vals, ders = eval_block(block, coeff, np.array([xx]), np.array([yy]))
        vals_out[i] = [vals["phi"][0], vals["cp"][0], vals["cm"][0]]
        flux_out[i] = [q[0] for q in fluxes(vals, ders)]
    return vals_out, flux_out


def interface_flux_jump(result: NeuralPNP2DResult):
    if len(result.blocks) == 1:
        return 0.0, 0.0
    jumps = []
    value_jumps = []
    yy = np.linspace(0.02, 0.98, 80)
    for i in range(len(result.blocks) - 1):
        xb = np.full_like(yy, result.blocks[i].x1)
        lv, ld = eval_block(result.blocks[i], result.coeffs[i], xb, yy)
        rv, rd = eval_block(result.blocks[i + 1], result.coeffs[i + 1], xb, yy)
        ljpx, _, ljmx, _ = fluxes(lv, ld)
        rjpx, _, rjmx, _ = fluxes(rv, rd)
        jumps.extend([np.max(np.abs(ljpx - rjpx)), np.max(np.abs(ljmx - rjmx))])
        value_jumps.append(np.max(np.abs(np.column_stack([lv["phi"] - rv["phi"], lv["cp"] - rv["cp"], lv["cm"] - rv["cm"]]))))
    return float(max(jumps)), float(max(value_jumps))


def axial_current_imbalance(result: NeuralPNP2DResult):
    """Return absolute and relative cross-section current variation."""

    x_sections = np.linspace(0.0, 1.0, 81)
    y = np.linspace(0.0, 1.0, 101)
    currents = []
    for x_section in x_sections:
        x = np.full_like(y, x_section)
        _, flux = predict_result(result, x, y)
        currents.append(float(cross_section_average(flux[:, 0] - flux[:, 2])))
    currents = np.asarray(currents)
    mean_current = float(np.mean(currents))
    absolute = float(np.max(np.abs(currents - mean_current)))
    relative = absolute / max(abs(mean_current), 1e-14)
    return absolute, float(relative)


def sg_edge_midpoint_current(result: NeuralPNP2DResult, reference_shape):
    """Evaluate neural charge current with the SG x-edge/y-node functional."""

    nx, ny = (int(reference_shape[0]), int(reference_shape[1]))
    x_edges = (np.arange(nx - 1, dtype=float) + 0.5) / (nx - 1)
    y_nodes = np.linspace(0.0, 1.0, ny)
    xx, yy = np.meshgrid(x_edges, y_nodes, indexing="ij")
    _, flux = predict_result(result, xx.ravel(), yy.ravel())
    charge_flux = (flux[:, 0] - flux[:, 2]).reshape(nx - 1, ny)
    return float(np.mean(cross_section_average(charge_flux, axis=1)))


def evaluate_against_reference(result: NeuralPNP2DResult, reference_state):
    phi_ref = np.asarray(reference_state["phi"])
    cp_ref = np.asarray(reference_state["cp"])
    cm_ref = np.asarray(reference_state["cm"])
    x = np.linspace(0.0, 1.0, phi_ref.shape[0])
    y = np.linspace(0.0, 1.0, phi_ref.shape[1])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    pred, _ = predict_result(result, xx.ravel(), yy.ravel())
    ref = np.column_stack([phi_ref.ravel(), cp_ref.ravel(), cm_ref.ravel()])
    err = pred - ref
    rel_l2 = np.sqrt(np.sum(err**2, axis=0) / np.maximum(np.sum(ref**2, axis=0), 1e-14))
    max_linf = np.max(np.abs(err), axis=0)
    flux_jump, value_jump = interface_flux_jump(result)
    current_imbalance, relative_current_imbalance = axial_current_imbalance(result)
    current = sg_edge_midpoint_current(result, phi_ref.shape)
    ref_current = float(reference_state.get("current", np.nan)) if isinstance(reference_state, dict) else np.nan
    relative_current_error = abs(current - ref_current) / max(abs(ref_current), 1e-14)
    return {
        "method": result.method,
        "max_rel_l2": float(np.max(rel_l2)),
        "rel_l2_phi": float(rel_l2[0]),
        "rel_l2_cp": float(rel_l2[1]),
        "rel_l2_cm": float(rel_l2[2]),
        "max_linf": float(np.max(max_linf)),
        "interface_flux_jump": flux_jump,
        "interface_value_jump": value_jump,
        "predicted_current": current,
        "reference_current": ref_current,
        "relative_current_error": float(relative_current_error),
        "log_guard_active": False,
        "weighted_residual_rms": float(np.sqrt(2.0 * result.cost / max(result.n_residuals, 1))),
        "axial_current_imbalance": current_imbalance,
        "relative_axial_current_imbalance": relative_current_imbalance,
        "train_time_s": result.train_time_s,
        "nfev": result.nfev,
        "n_residuals": result.n_residuals,
        "parameters": int(sum(3 * block.nfeat for block in result.blocks)),
        "cost": result.cost,
        "success": result.success,
    }
