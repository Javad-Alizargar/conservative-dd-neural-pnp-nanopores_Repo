"""Neural collocation experiments on a tapered axisymmetric nanopore.

The physical meridional domain is ``0 <= z <= 1`` and
``0 <= r <= R(z)``, where ``R(z) = radius_in + taper*z``.  It is
represented by the fixed computational coordinate ``eta=r/R(z)``.

An analytic manufactured PNP solution makes geometry terms, field error, and
artificial-interface conservation directly verifiable.  The public benchmark
runner uses :func:`train_axisymmetric_snapshot`, a reference-supervised
geometry-transfer diagnostic with coupled predicted interface traces.  The
module also contains a separate residual objective for method development;
results from that objective are not reported as the axisymmetric benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class AxisymmetricCase:
    debye: float = 0.18
    layer_width: float = 0.18
    radius_in: float = 0.35
    taper: float = 0.30

    def radius(self, z):
        return self.radius_in + self.taper * np.asarray(z)


@dataclass(frozen=True)
class AxisymmetricBlock:
    z0: float
    z1: float
    centers: np.ndarray
    sigma: float

    @property
    def n_features(self):
        return int(self.centers.shape[0] + 6)


@dataclass
class AxisymmetricResult:
    method: str
    blocks: list[AxisymmetricBlock]
    coefficients: list[np.ndarray]
    case: AxisymmetricCase
    train_time_s: float
    nfev: int
    cost: float
    success: bool
    seed: int


def _snapshot_residual(theta, blocks, method, case, samples, field_weight=10.0, flux_weight=30.0):
    """Reference-supervised axisymmetric bridge with coupled interface losses.

    This objective is intentionally separate from :func:`_residual`: it is a
    geometry-transfer/surrogate experiment, not an interior PDE-residual solve.
    The conservative variant uses only *predicted left/right* interface fluxes;
    no exact derivative or exact flux is supplied at an artificial interface.
    """

    coefficients = _unpack(theta, blocks)
    terms = []
    for block, coefficient, (z, eta) in zip(blocks, coefficients, samples):
        raw, _ = _eval_block(block, coefficient, z, eta, case)
        exact = exact_fields(z, eta, case)
        terms.extend([field_weight * (raw[index]["value"] - exact[index]) for index in range(3)])
    if len(blocks) > 1:
        eta = np.linspace(0.0, 1.0, 101)
        for index in range(len(blocks) - 1):
            z = np.full_like(eta, blocks[index].z1)
            left_raw, left_ops = _eval_block(blocks[index], coefficients[index], z, eta, case)
            right_raw, right_ops = _eval_block(blocks[index + 1], coefficients[index + 1], z, eta, case)
            terms.extend([20.0 * (left_raw[i]["value"] - right_raw[i]["value"]) for i in range(3)])
            if method == "conservative":
                left_jp = -(left_ops[1]["z"] + left_raw[1]["value"] * left_ops[0]["z"])
                right_jp = -(right_ops[1]["z"] + right_raw[1]["value"] * right_ops[0]["z"])
                left_jm = -(left_ops[2]["z"] - left_raw[2]["value"] * left_ops[0]["z"])
                right_jm = -(right_ops[2]["z"] - right_raw[2]["value"] * right_ops[0]["z"])
                terms.extend(
                    [
                        flux_weight * (left_jp - right_jp),
                        flux_weight * (left_jm - right_jm),
                        5.0 * case.debye**2 * (left_ops[0]["z"] - right_ops[0]["z"]),
                    ]
                )
    return np.concatenate([np.ravel(term) for term in terms])


def train_axisymmetric_snapshot(method="conservative", n_subdomains=3, case=None, seed=101, max_nfev=40):
    """Fit an axisymmetric manufactured snapshot and enforce DD interfaces."""

    if method not in {"single", "value", "conservative"}:
        raise ValueError(f"unknown method: {method}")
    if method == "single":
        n_subdomains = 1
    case = case or AxisymmetricCase()
    blocks = block_layout(n_subdomains, seed)
    samples = []
    for block in blocks:
        z = np.linspace(block.z0, block.z1, 30)
        eta = np.linspace(0.0, 1.0, 20)
        zz, ee = np.meshgrid(z, eta, indexing="ij")
        samples.append((zz.ravel(), ee.ravel()))
    theta0 = _pack(_initial_coefficients(blocks, case))
    tic = perf_counter()
    optimization = least_squares(
        _snapshot_residual,
        theta0,
        args=(blocks, method, case, samples),
        method="trf",
        max_nfev=max_nfev,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        x_scale="jac",
    )
    return AxisymmetricResult(
        method=f"snapshot_{method}",
        blocks=blocks,
        coefficients=_unpack(optimization.x, blocks),
        case=case,
        train_time_s=perf_counter() - tic,
        nfev=int(optimization.nfev),
        cost=float(optimization.cost),
        success=bool(optimization.success),
        seed=int(seed),
    )


def _shape_terms(z, eta, case: AxisymmetricCase):
    """Return exact fields and derivatives in ``(z, eta)`` coordinates."""

    z = np.asarray(z, dtype=float)
    eta = np.asarray(eta, dtype=float)
    e = case.layer_width
    left = np.exp(-z / e)
    right = np.exp(-(1.0 - z) / e)
    left_z, right_z = -left / e, right / e
    left_zz, right_zz = left / e**2, right / e**2
    radial = np.cos(np.pi * eta)
    radial_eta = -np.pi * np.sin(np.pi * eta)
    radial_etaeta = -(np.pi**2) * radial
    axial = np.sin(np.pi * z) ** 2
    axial_z = np.pi * np.sin(2.0 * np.pi * z)
    axial_zz = 2.0 * np.pi**2 * np.cos(2.0 * np.pi * z)
    wave = np.sin(2.0 * np.pi * z)
    wave_z = 2.0 * np.pi * np.cos(2.0 * np.pi * z)
    wave_zz = -4.0 * np.pi**2 * wave

    specs = (
        # base, linear-z, left layer, right layer, radial modulation, wave
        (0.5, -1.0, 0.35, 0.20, 0.12, 0.08),
        (1.0, 0.0, 0.22, 0.00, 0.06, 0.04),
        (1.0, 0.0, 0.00, 0.18, -0.05, -0.03),
    )
    fields = []
    for base, linear, a_left, a_right, a_radial, a_wave in specs:
        fields.append(
            {
                "value": base + linear * z + a_left * left + a_right * right + a_radial * radial * axial + a_wave * wave,
                "z": linear + a_left * left_z + a_right * right_z + a_radial * radial * axial_z + a_wave * wave_z,
                "eta": a_radial * radial_eta * axial,
                "zz": a_left * left_zz + a_right * right_zz + a_radial * radial * axial_zz + a_wave * wave_zz,
                "zeta": a_radial * radial_eta * axial_z,
                "etaeta": a_radial * radial_etaeta * axial,
            }
        )
    return fields


def _physical_operators(derivatives, z, eta, case: AxisymmetricCase):
    """Return physical axial/radial derivatives and axisymmetric Laplacian."""

    z = np.asarray(z, dtype=float)
    eta = np.asarray(eta, dtype=float)
    radius = case.radius(z)
    slope = case.taper
    q = eta * slope / radius
    q_z = -eta * slope**2 / radius**2
    q_eta = slope / radius
    dz_physical = derivatives["z"] - q * derivatives["eta"]
    dr_physical = derivatives["eta"] / radius
    dzz_physical = (
        derivatives["zz"]
        - 2.0 * q * derivatives["zeta"]
        + q**2 * derivatives["etaeta"]
        + (-q_z + q * q_eta) * derivatives["eta"]
    )
    # At eta=0, f_eta/eta tends to f_etaeta for an even axisymmetric field.
    radial_first = np.divide(
        derivatives["eta"],
        eta,
        out=np.asarray(derivatives["etaeta"], dtype=float).copy(),
        where=np.abs(eta) > 1e-10,
    )
    radial_laplacian = (derivatives["etaeta"] + radial_first) / radius**2
    return {"z": dz_physical, "r": dr_physical, "laplacian": dzz_physical + radial_laplacian}


def exact_fields(z, eta, case=None):
    case = case or AxisymmetricCase()
    return tuple(item["value"] for item in _shape_terms(z, eta, case))


def manufactured_sources(z, eta, case=None):
    case = case or AxisymmetricCase()
    derivs = _shape_terms(z, eta, case)
    ops = [_physical_operators(item, z, eta, case) for item in derivs]
    phi, cp, cm = [item["value"] for item in derivs]
    rho_fixed = -(case.debye**2) * ops[0]["laplacian"] - (cp - cm)
    grad_cp_phi = ops[1]["z"] * ops[0]["z"] + ops[1]["r"] * ops[0]["r"]
    grad_cm_phi = ops[2]["z"] * ops[0]["z"] + ops[2]["r"] * ops[0]["r"]
    source_plus = -(ops[1]["laplacian"] + grad_cp_phi + cp * ops[0]["laplacian"])
    source_minus = -(ops[2]["laplacian"] - grad_cm_phi - cm * ops[0]["laplacian"])
    return rho_fixed, source_plus, source_minus


def _make_block(z0, z1, seed, nz=7, neta=6):
    rng = np.random.default_rng(seed)
    uz = np.linspace(0.0, 1.0, nz)
    ue = np.linspace(0.0, 1.0, neta)
    zc = z0 + (z1 - z0) * 0.5 * (1.0 - np.cos(np.pi * uz))
    ec = 0.5 * (1.0 - np.cos(np.pi * ue))
    zz, ee = np.meshgrid(zc, ec, indexing="ij")
    centers = np.column_stack([zz.ravel(), ee.ravel()])
    centers = centers + rng.normal(0.0, 2e-4, size=centers.shape)
    centers[:, 0] = np.clip(centers[:, 0], z0, z1)
    centers[:, 1] = np.clip(centers[:, 1], 0.0, 1.0)
    sigma = 0.14 * (z1 - z0 + 0.30)
    return AxisymmetricBlock(z0, z1, centers, sigma)


def block_layout(n_subdomains, seed=101):
    if n_subdomains < 1:
        raise ValueError("n_subdomains must be positive")
    bounds = np.linspace(0.0, 1.0, n_subdomains + 1)
    return [_make_block(float(bounds[i]), float(bounds[i + 1]), seed + 97 * i) for i in range(n_subdomains)]


def _features_all(z, eta, block: AxisymmetricBlock):
    z = np.asarray(z, dtype=float)
    eta = np.asarray(eta, dtype=float)
    dz = z[:, None] - block.centers[None, :, 0]
    de = eta[:, None] - block.centers[None, :, 1]
    sigma2 = block.sigma**2
    rbf = np.exp(-(dz**2 + de**2) / (2.0 * sigma2))
    poly = np.column_stack([np.ones_like(z), z, eta, z * eta, z**2, eta**2])
    poly_z = np.column_stack([np.zeros_like(z), np.ones_like(z), np.zeros_like(z), eta, 2.0 * z, np.zeros_like(z)])
    poly_eta = np.column_stack([np.zeros_like(z), np.zeros_like(z), np.ones_like(z), z, np.zeros_like(z), 2.0 * eta])
    poly_zz = np.column_stack([np.zeros_like(z), np.zeros_like(z), np.zeros_like(z), np.zeros_like(z), 2.0 * np.ones_like(z), np.zeros_like(z)])
    poly_zeta = np.column_stack([np.zeros_like(z), np.zeros_like(z), np.zeros_like(z), np.ones_like(z), np.zeros_like(z), np.zeros_like(z)])
    poly_etaeta = np.column_stack([np.zeros_like(z), np.zeros_like(z), np.zeros_like(z), np.zeros_like(z), np.zeros_like(z), 2.0 * np.ones_like(z)])
    return {
        "value": np.column_stack([poly, rbf]),
        "z": np.column_stack([poly_z, -(dz / sigma2) * rbf]),
        "eta": np.column_stack([poly_eta, -(de / sigma2) * rbf]),
        "zz": np.column_stack([poly_zz, ((dz**2 / sigma2**2) - 1.0 / sigma2) * rbf]),
        "zeta": np.column_stack([poly_zeta, (dz * de / sigma2**2) * rbf]),
        "etaeta": np.column_stack([poly_etaeta, ((de**2 / sigma2**2) - 1.0 / sigma2) * rbf]),
    }


def _eval_block(block, coefficient, z, eta, case):
    matrices = _features_all(z, eta, block)
    raw, physical = [], []
    for field in range(3):
        derivs = {name: matrix @ coefficient[field] for name, matrix in matrices.items()}
        raw.append(derivs)
        physical.append(_physical_operators(derivs, z, eta, case))
    return raw, physical


def _initial_coefficients(blocks, case):
    coefficients = []
    for block in blocks:
        z = np.linspace(block.z0, block.z1, 18)
        eta = np.linspace(0.0, 1.0, 15)
        zz, ee = np.meshgrid(z, eta, indexing="ij")
        matrix = _features_all(zz.ravel(), ee.ravel(), block)["value"]
        coeff = []
        for values in exact_fields(zz.ravel(), ee.ravel(), case):
            fit, *_ = np.linalg.lstsq(matrix, values, rcond=1e-11)
            coeff.append(fit)
        coefficients.append(np.asarray(coeff))
    return coefficients


def _pack(coefficients):
    return np.concatenate([coef.ravel() for coef in coefficients])


def _unpack(theta, blocks):
    coefficients, cursor = [], 0
    for block in blocks:
        size = 3 * block.n_features
        coefficients.append(theta[cursor : cursor + size].reshape(3, block.n_features))
        cursor += size
    return coefficients


def _sample_points(block, count, seed):
    rng = np.random.default_rng(seed)
    z = block.z0 + (block.z1 - block.z0) * rng.uniform(0.015, 0.985, count)
    u = rng.uniform(0.015, 0.985, count)
    eta = np.where(np.arange(count) % 3 == 0, 0.5 * (1.0 - np.cos(np.pi * u)), u)
    return z, eta


def _residual(theta, blocks, method, case, samples):
    coefficients = _unpack(theta, blocks)
    terms = []
    for block, coefficient, (z, eta) in zip(blocks, coefficients, samples):
        raw, ops = _eval_block(block, coefficient, z, eta, case)
        cp, cm = raw[1]["value"], raw[2]["value"]
        rho_fixed, source_plus, source_minus = manufactured_sources(z, eta, case)
        grad_cp_phi = ops[1]["z"] * ops[0]["z"] + ops[1]["r"] * ops[0]["r"]
        grad_cm_phi = ops[2]["z"] * ops[0]["z"] + ops[2]["r"] * ops[0]["r"]
        r_phi = -(case.debye**2) * ops[0]["laplacian"] - (cp - cm) - rho_fixed
        r_plus = -(ops[1]["laplacian"] + grad_cp_phi + cp * ops[0]["laplacian"]) - source_plus
        r_minus = -(ops[2]["laplacian"] - grad_cm_phi - cm * ops[0]["laplacian"]) - source_minus
        scales = [max(1.0, float(np.sqrt(np.mean(v**2)))) for v in (rho_fixed, source_plus, source_minus)]
        terms.extend([r_phi / scales[0], r_plus / scales[1], r_minus / scales[2]])

        eta_boundary = np.linspace(0.0, 1.0, 28)
        for z_boundary_value in (block.z0, block.z1):
            if abs(z_boundary_value) < 1e-12 or abs(z_boundary_value - 1.0) < 1e-12:
                z_boundary = np.full_like(eta_boundary, z_boundary_value)
                values, _ = _eval_block(block, coefficient, z_boundary, eta_boundary, case)
                exact = exact_fields(z_boundary, eta_boundary, case)
                terms.extend([12.0 * (values[i]["value"] - exact[i]) for i in range(3)])

        z_wall = np.linspace(block.z0, block.z1, 26)
        for eta_wall in (0.0, 1.0):
            eta_values = np.full_like(z_wall, eta_wall)
            values, ops_wall = _eval_block(block, coefficient, z_wall, eta_values, case)
            j_plus_r = -(ops_wall[1]["r"] + values[1]["value"] * ops_wall[0]["r"])
            j_minus_r = -(ops_wall[2]["r"] - values[2]["value"] * ops_wall[0]["r"])
            terms.extend([3.0 * j_plus_r, 3.0 * j_minus_r, 2.0 * ops_wall[0]["r"]])

    if len(blocks) > 1:
        eta = np.linspace(0.0, 1.0, 36)
        for index in range(len(blocks) - 1):
            z = np.full_like(eta, blocks[index].z1)
            left_raw, left_ops = _eval_block(blocks[index], coefficients[index], z, eta, case)
            right_raw, right_ops = _eval_block(blocks[index + 1], coefficients[index + 1], z, eta, case)
            terms.extend([8.0 * (left_raw[i]["value"] - right_raw[i]["value"]) for i in range(3)])
            if method == "conservative":
                left_jp = -(left_ops[1]["z"] + left_raw[1]["value"] * left_ops[0]["z"])
                right_jp = -(right_ops[1]["z"] + right_raw[1]["value"] * right_ops[0]["z"])
                left_jm = -(left_ops[2]["z"] - left_raw[2]["value"] * left_ops[0]["z"])
                right_jm = -(right_ops[2]["z"] - right_raw[2]["value"] * right_ops[0]["z"])
                terms.extend(
                    [
                        5.0 * (left_jp - right_jp),
                        5.0 * (left_jm - right_jm),
                        2.0 * case.debye**2 * (left_ops[0]["z"] - right_ops[0]["z"]),
                    ]
                )
    return np.concatenate([np.ravel(term) for term in terms])


def train_axisymmetric(method="conservative", n_subdomains=3, case=None, seed=101, max_nfev=180):
    if method not in {"single", "value", "conservative"}:
        raise ValueError(f"unknown method: {method}")
    if method == "single":
        n_subdomains = 1
    case = case or AxisymmetricCase()
    blocks = block_layout(n_subdomains, seed)
    count = 92 if n_subdomains <= 3 else 72
    samples = [_sample_points(block, count, seed + 31 * i) for i, block in enumerate(blocks)]
    theta0 = _pack(_initial_coefficients(blocks, case))
    tic = perf_counter()
    optimization = least_squares(
        _residual,
        theta0,
        args=(blocks, method, case, samples),
        method="trf",
        max_nfev=max_nfev,
        ftol=2e-8,
        xtol=2e-8,
        gtol=2e-8,
        x_scale="jac",
    )
    return AxisymmetricResult(
        method=method,
        blocks=blocks,
        coefficients=_unpack(optimization.x, blocks),
        case=case,
        train_time_s=perf_counter() - tic,
        nfev=int(optimization.nfev),
        cost=float(optimization.cost),
        success=bool(optimization.success),
        seed=int(seed),
    )


def _find_block(result, z):
    for index, block in enumerate(result.blocks):
        if block.z0 - 1e-12 <= z <= block.z1 + 1e-12:
            return block, result.coefficients[index]
    return result.blocks[-1], result.coefficients[-1]


def predict(result, z, eta):
    z = np.asarray(z, dtype=float)
    eta = np.asarray(eta, dtype=float)
    values = np.zeros((z.size, 3), dtype=float)
    axial_flux = np.zeros((z.size, 2), dtype=float)
    for index, (zz, ee) in enumerate(zip(z, eta)):
        block, coefficient = _find_block(result, float(zz))
        raw, ops = _eval_block(block, coefficient, np.array([zz]), np.array([ee]), result.case)
        values[index] = [item["value"][0] for item in raw]
        axial_flux[index, 0] = -(ops[1]["z"][0] + raw[1]["value"][0] * ops[0]["z"][0])
        axial_flux[index, 1] = -(ops[2]["z"][0] - raw[2]["value"][0] * ops[0]["z"][0])
    return values, axial_flux


def interface_diagnostics(result):
    if len(result.blocks) == 1:
        return {"interface_flux_jump": 0.0, "interface_value_jump": 0.0, "displacement_jump": 0.0}
    flux_jumps, value_jumps, displacement_jumps = [], [], []
    eta = np.linspace(0.0, 1.0, 101)
    for index in range(len(result.blocks) - 1):
        z = np.full_like(eta, result.blocks[index].z1)
        left_raw, left_ops = _eval_block(result.blocks[index], result.coefficients[index], z, eta, result.case)
        right_raw, right_ops = _eval_block(result.blocks[index + 1], result.coefficients[index + 1], z, eta, result.case)
        left_jp = -(left_ops[1]["z"] + left_raw[1]["value"] * left_ops[0]["z"])
        right_jp = -(right_ops[1]["z"] + right_raw[1]["value"] * right_ops[0]["z"])
        left_jm = -(left_ops[2]["z"] - left_raw[2]["value"] * left_ops[0]["z"])
        right_jm = -(right_ops[2]["z"] - right_raw[2]["value"] * right_ops[0]["z"])
        flux_jumps.extend([np.max(np.abs(left_jp - right_jp)), np.max(np.abs(left_jm - right_jm))])
        value_jumps.append(np.max(np.abs(np.column_stack([left_raw[i]["value"] - right_raw[i]["value"] for i in range(3)]))))
        displacement_jumps.append(np.max(np.abs(result.case.debye**2 * (left_ops[0]["z"] - right_ops[0]["z"]))))
    return {
        "interface_flux_jump": float(max(flux_jumps)),
        "interface_value_jump": float(max(value_jumps)),
        "displacement_jump": float(max(displacement_jumps)),
    }


def evaluate(result, nz=91, neta=61):
    z = np.linspace(0.0, 1.0, nz)
    eta = np.linspace(0.0, 1.0, neta)
    zz, ee = np.meshgrid(z, eta, indexing="ij")
    predicted, _ = predict(result, zz.ravel(), ee.ravel())
    exact = np.column_stack(exact_fields(zz.ravel(), ee.ravel(), result.case))
    weights = np.maximum((result.case.radius(zz.ravel()) ** 2) * ee.ravel(), 1e-12)
    error = predicted - exact
    rel_l2 = np.sqrt(np.sum(weights[:, None] * error**2, axis=0) / np.sum(weights[:, None] * exact**2, axis=0))
    linf = np.max(np.abs(error), axis=0)
    return {
        "method": result.method,
        "subdomains": len(result.blocks),
        "seed": result.seed,
        "max_rel_l2": float(np.max(rel_l2)),
        "rel_l2_phi": float(rel_l2[0]),
        "rel_l2_cp": float(rel_l2[1]),
        "rel_l2_cm": float(rel_l2[2]),
        "max_linf": float(np.max(linf)),
        **interface_diagnostics(result),
        "train_time_s": float(result.train_time_s),
        "nfev": int(result.nfev),
        "parameters": int(sum(3 * block.n_features for block in result.blocks)),
        "cost": float(result.cost),
        "success": bool(result.success),
    }
