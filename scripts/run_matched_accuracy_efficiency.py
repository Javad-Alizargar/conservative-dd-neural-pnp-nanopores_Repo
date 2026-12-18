#!/usr/bin/env python3
"""Matched-accuracy timing of conservative neural DD and SG finite volume."""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.residual_pnp_2d import evaluate_against_reference, residual_benchmark_case, train_residual_pnp_2d
from src.sg_pnp_2d import cross_section_average, sg_edge_fluxes, solve_voltage_2d


def interpolate_fields(solution, nx, ny, reference_shape):
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    xr = np.linspace(0.0, 1.0, reference_shape[0])
    yr = np.linspace(0.0, 1.0, reference_shape[1])
    xx, yy = np.meshgrid(xr, yr, indexing="ij")
    points = np.column_stack([xx.ravel(), yy.ravel()])
    fields = []
    for name in ("phi", "cp", "cm"):
        interpolator = RegularGridInterpolator((x, y), np.asarray(solution[name]), bounds_error=False, fill_value=None)
        fields.append(interpolator(points))
    return np.column_stack(fields).reshape(reference_shape + (3,))


def current_on_reference_edges(solution, nx, ny, reference_shape):
    """Map SG charge flux to the common reference edge/y-node grid.

    Linear extrapolation is used only where the common boundary-adjacent
    x-edge midpoints lie outside a coarser grid's edge-midpoint span.
    """

    hx = 1.0 / (nx - 1)
    hy = 1.0 / (ny - 1)
    jpx, jmx, _, _ = sg_edge_fluxes(
        np.asarray(solution["phi"]), np.asarray(solution["cp"]), np.asarray(solution["cm"]), hx, hy
    )
    x_edges = (np.arange(nx - 1, dtype=float) + 0.5) / (nx - 1)
    y_nodes = np.linspace(0.0, 1.0, ny)
    xr_edges = (np.arange(reference_shape[0] - 1, dtype=float) + 0.5) / (reference_shape[0] - 1)
    yr_nodes = np.linspace(0.0, 1.0, reference_shape[1])
    xx, yy = np.meshgrid(xr_edges, yr_nodes, indexing="ij")
    interpolator = RegularGridInterpolator((x_edges, y_nodes), jpx - jmx, bounds_error=False, fill_value=None)
    mapped = interpolator(np.column_stack([xx.ravel(), yy.ravel()])).reshape(reference_shape[0] - 1, reference_shape[1])
    return float(np.mean(cross_section_average(mapped, axis=1)))


def error_metrics(prediction, reference_fields, predicted_current, reference_current):
    error = prediction.reshape(-1, 3) - reference_fields.reshape(-1, 3)
    exact = reference_fields.reshape(-1, 3)
    rel_l2 = np.sqrt(np.sum(error**2, axis=0) / np.maximum(np.sum(exact**2, axis=0), 1e-14))
    return float(np.max(rel_l2)), float(abs(predicted_current - reference_current) / max(abs(reference_current), 1e-14))


def median_iqr(values):
    values = np.asarray(values, dtype=float)
    return float(np.median(values)), float(np.quantile(values, 0.25)), float(np.quantile(values, 0.75))


def system_value(command, fallback="unknown"):
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return fallback


def main():
    result_dir = ROOT / "results"
    table_dir = ROOT / "tables"
    result_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    voltage = 1.0
    base_case = residual_benchmark_case()

    # The common accuracy reference is the corrected 27 x 17 SG solution used
    # to assess the residual-trained neural benchmark.
    reference_solution = solve_voltage_2d(base_case, voltage)
    reference = {name: np.asarray(reference_solution[name]).tolist() for name in ("phi", "cp", "cm", "rho_fixed")}
    reference["current"] = float(reference_solution["current"])
    reference_fields = np.stack([np.asarray(reference[name]) for name in ("phi", "cp", "cm")], axis=-1)
    reference_shape = reference_fields.shape[:2]
    reference_current = current_on_reference_edges(reference_solution, base_case.nx, base_case.ny, reference_shape)
    reference["current"] = reference_current
    rows = []
    raw_neural_times = []

    for nx, ny in [(13, 9), (17, 11), (21, 13), (25, 15)]:
        case = replace(base_case, nx=nx, ny=ny)
        solve_voltage_2d(case, voltage)  # warm-up outside the measured repeats
        times, solutions = [], []
        for _ in range(7):
            tic = perf_counter()
            solution = solve_voltage_2d(case, voltage)
            times.append(perf_counter() - tic)
            solutions.append(solution)
        median, q1, q3 = median_iqr(times)
        prediction = interpolate_fields(solutions[-1], nx, ny, reference_shape)
        common_current = current_on_reference_edges(solutions[-1], nx, ny, reference_shape)
        field_error, current_error = error_metrics(prediction, reference_fields, common_current, reference_current)
        rows.append(
            {
                "solver": "SG finite volume",
                "case": f"{nx}x{ny}",
                "replicate": "median of 7",
                "wall_time_repeats_s": json.dumps(times),
                "max_rel_l2": field_error,
                "relative_current_error": current_error,
                "wall_time_median_s": median,
                "wall_time_q1_s": q1,
                "wall_time_q3_s": q3,
                "unknowns_or_parameters": int(3 * (nx - 2) * ny),
                "nfev": int(solutions[-1]["nfev"]),
            }
        )

    train_residual_pnp_2d(
        "dd_conservative_2d_residual", case=base_case, voltage=voltage, seed=41, max_nfev=340, sample_scale=1.0
    )  # warm-up outside the measured repeats
    for seed in (41, 42, 43):
        times, results = [], []
        for _ in range(3):
            tic = perf_counter()
            result = train_residual_pnp_2d(
                "dd_conservative_2d_residual",
                case=base_case,
                voltage=voltage,
                seed=seed,
                max_nfev=340,
                sample_scale=1.0,
            )
            times.append(perf_counter() - tic)
            results.append(result)
        raw_neural_times.extend(times)
        result = results[-1]
        median, q1, q3 = median_iqr(times)
        metrics = evaluate_against_reference(result, reference)
        rows.append(
            {
                "solver": "conservative DD neural collocation",
                "case": "3 subdomains",
                "replicate": f"seed {seed}; median of 3 timings",
                "wall_time_repeats_s": json.dumps(times),
                "max_rel_l2": metrics["max_rel_l2"],
                "relative_current_error": abs(metrics["predicted_current"] - metrics["reference_current"])
                / max(abs(metrics["reference_current"]), 1e-14),
                "wall_time_median_s": median,
                "wall_time_q1_s": q1,
                "wall_time_q3_s": q3,
                "unknowns_or_parameters": metrics["parameters"],
                "nfev": metrics["nfev"],
            }
        )

    fieldnames = list(rows[0].keys())
    for path in [result_dir / "matched_accuracy_efficiency.csv", table_dir / "matched_accuracy_efficiency.csv"]:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    neural_rows = [row for row in rows if row["solver"].startswith("conservative")]
    neural_field_target = float(np.median([row["max_rel_l2"] for row in neural_rows]))
    neural_current_target = float(np.median([row["relative_current_error"] for row in neural_rows]))
    neural_time = median_iqr(raw_neural_times)
    matched = [
        row
        for row in rows
        if row["solver"].startswith("SG")
        and row["max_rel_l2"] <= neural_field_target
        and row["relative_current_error"] <= neural_current_target
    ]
    summary = {
        "hardware": platform.platform(),
        "processor": system_value(["sysctl", "-n", "machdep.cpu.brand_string"], platform.processor() or "unknown"),
        "memory_bytes": int(system_value(["sysctl", "-n", "hw.memsize"], "0")),
        "macos": system_value(["sw_vers", "-productVersion"]),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "threads": 1,
        "timing_protocol": "warm process; one unmeasured warm-up for each SG candidate grid and one seed-41 neural warm-up; 7 SG repeats per grid and 3 complete training-function calls for each of 3 neural seeds; excludes imports, reference construction, and post-processing",
        "reference_grid": "27x17",
        "current_mapping": "linear interpolation to the common 26x17 x-edge/y-node points with trapezoidal half weights at y walls; linear extrapolation at the two boundary-adjacent x-edge columns for coarser SG grids",
        "neural_field_target": neural_field_target,
        "neural_current_target": neural_current_target,
        "neural_time_median_s": neural_time[0],
        "neural_time_q1_s": neural_time[1],
        "neural_time_q3_s": neural_time[2],
        "smallest_sg_case_meeting_both_targets": matched[0]["case"] if matched else None,
        "matched_sg_time_median_s": matched[0]["wall_time_median_s"] if matched else None,
        "single_case_speed_ratio_neural_over_sg": neural_time[0] / matched[0]["wall_time_median_s"] if matched else None,
    }
    (result_dir / "matched_accuracy_efficiency_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
