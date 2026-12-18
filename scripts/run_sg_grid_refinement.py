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
from src.sg_pnp_2d import solve_voltage_2d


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
        relative_current = abs(solution["current"] - reference["current"]) / max(abs(reference["current"]), 1e-14)
        rows.append(
            {
                "grid": f"{shape[0]}x{shape[1]}",
                "reference_grid": f"{reference_shape[0]}x{reference_shape[1]}",
                "current": float(solution["current"]),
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
                "comparison": "bilinear interpolation onto the 41x25 SG nodes",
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
