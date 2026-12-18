#!/usr/bin/env python3
"""Quantify the discrete-reference difference for the residual 2D SG case."""

from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.residual_pnp_2d import residual_benchmark_case
from src.sg_pnp_2d import cross_section_average, sg_edge_fluxes, solve_voltage_2d


def interpolate_fields(solution, shape, reference_shape):
    x = np.linspace(0.0, 1.0, shape[0])
    y = np.linspace(0.0, 1.0, shape[1])
    xr = np.linspace(0.0, 1.0, reference_shape[0])
    yr = np.linspace(0.0, 1.0, reference_shape[1])
    xx, yy = np.meshgrid(xr, yr, indexing="ij")
    points = np.column_stack([xx.ravel(), yy.ravel()])
    return np.column_stack(
        [RegularGridInterpolator((x, y), np.asarray(solution[name]))(points) for name in ("phi", "cp", "cm")]
    )


def current_on_reference_edges(solution, shape, reference_shape):
    """Map charge flux to reference edges, extrapolating only at outer edge columns."""
    hx = 1.0 / (shape[0] - 1)
    hy = 1.0 / (shape[1] - 1)
    jpx, jmx, _, _ = sg_edge_fluxes(
        np.asarray(solution["phi"]), np.asarray(solution["cp"]), np.asarray(solution["cm"]), hx, hy
    )
    x_edges = (np.arange(shape[0] - 1, dtype=float) + 0.5) / (shape[0] - 1)
    y_nodes = np.linspace(0.0, 1.0, shape[1])
    xr_edges = (np.arange(reference_shape[0] - 1, dtype=float) + 0.5) / (reference_shape[0] - 1)
    yr_nodes = np.linspace(0.0, 1.0, reference_shape[1])
    xx, yy = np.meshgrid(xr_edges, yr_nodes, indexing="ij")
    interpolator = RegularGridInterpolator((x_edges, y_nodes), jpx - jmx, bounds_error=False, fill_value=None)
    mapped = interpolator(np.column_stack([xx.ravel(), yy.ravel()])).reshape(reference_shape[0] - 1, reference_shape[1])
    return float(np.mean(cross_section_average(mapped, axis=1)))


def main():
    case = residual_benchmark_case()
    grids = [(27, 17), (33, 21), (41, 25)]
    solutions = {}
    timings = {}
    for nx, ny in grids:
        start = perf_counter()
        solutions[(nx, ny)] = solve_voltage_2d(replace(case, nx=nx, ny=ny), 1.0)
        timings[(nx, ny)] = perf_counter() - start

    reference_shape = grids[-1]
    reference = solutions[reference_shape]
    reference_current = current_on_reference_edges(reference, reference_shape, reference_shape)
    reference_fields = np.column_stack(
        [np.asarray(reference[name]).ravel() for name in ("phi", "cp", "cm")]
    )
    rows = []
    for shape in grids:
        solution = solutions[shape]
        prediction = interpolate_fields(solution, shape, reference_shape)
        relative_l2 = np.sqrt(
            np.sum((prediction - reference_fields) ** 2, axis=0)
            / np.maximum(np.sum(reference_fields**2, axis=0), 1e-14)
        )
        common_current = current_on_reference_edges(solution, shape, reference_shape)
        relative_current = abs(common_current - reference_current) / max(abs(reference_current), 1e-14)
        rows.append(
            {
                "grid": f"{shape[0]}x{shape[1]}",
                "reference_grid": f"{reference_shape[0]}x{reference_shape[1]}",
                "current": common_current,
                "rel_l2_phi": float(relative_l2[0]),
                "rel_l2_cp": float(relative_l2[1]),
                "rel_l2_cm": float(relative_l2[2]),
                "max_rel_l2": float(np.max(relative_l2)),
                "relative_current_difference": float(relative_current),
                "nfev": int(solution["nfev"]),
                "wall_time_s": float(timings[shape]),
            }
        )

    for directory in (ROOT / "results", ROOT / "tables"):
        directory.mkdir(exist_ok=True)
        with (directory / "sg_grid_refinement.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (ROOT / "results" / "sg_grid_refinement_summary.json").write_text(
        json.dumps(
            {
                "voltage": 1.0,
                "field_comparison": "bilinear interpolation onto the 41x25 SG nodes",
                "current_comparison": "linear mapping to the common 40x25 x-edge/y-node points with trapezoidal half weights at y walls, with extrapolation at the two boundary-adjacent x-edge columns for coarser grids",
                "continuum_claim": False,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
