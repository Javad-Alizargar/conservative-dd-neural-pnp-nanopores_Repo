#!/usr/bin/env python3
"""Reassess rectangular PNP predictions on two grids and sample the whole interface.

No new timing measurements enter the speed ratios. This script reads the
recorded solver calls from matched_accuracy_efficiency.csv, so running the
timing benchmark again first would change the machine-specific ratios.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_matched_accuracy_efficiency as cost
from src import residual_pnp_2d as nn
from src.sg_pnp_2d import solve_voltage_2d

ASSESSMENTS = ((27, 17), (41, 25))
CANDIDATES = ((13, 9), (17, 11), (21, 13), (25, 15))
SEEDS = (41, 42, 43)
FULL = "dd_conservative_2d_residual"


def grid(shape):
    return f"{shape[0]}x{shape[1]}"


def recorded_medians(path):
    """Pool all nine neural runs and take a separate seven-run median per SG grid."""
    times = {}
    neural = []
    pending = {f"seed {seed}" for seed in SEEDS}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            samples = json.loads(row["wall_time_repeats_s"])
            if not all(np.isfinite(t) and t > 0 for t in samples):
                raise ValueError("All recorded solver times must be finite and positive")
            if row["solver"] == "SG finite volume":
                if row["case"] in times or len(samples) != 7:
                    raise ValueError("Expected seven repeats for each distinct SG grid")
                times[row["case"]] = float(np.median(samples))
            elif row["solver"] == "conservative DD neural collocation" and len(samples) == 3:
                key = row["replicate"].partition(";")[0]
                if key not in pending:
                    raise ValueError("Unexpected or repeated neural seed")
                pending.remove(key)
                neural.extend(samples)
            else:
                raise ValueError(f"Unexpected timing record for {row['solver']}")
    if len(neural) != 9 or set(times) != {grid(shape) for shape in CANDIDATES}:
        raise ValueError("Incomplete timing data")
    return float(np.median(neural)), times


def select_grid(errors, field_target, current_target):
    """Restrict the search to the original timed candidates and use both cutoffs."""
    for shape in CANDIDATES:
        name = grid(shape)
        field, current = errors[name]
        if field <= field_target and current <= current_target:
            return name
    raise ValueError("No timed SG candidate meets both accuracy targets")


def dense_jump(result):
    """Peak magnitude across both species and all interfaces, including both walls."""
    if len(result.blocks) == 1:
        return None, None
    y = np.linspace(0.0, 1.0, 2001)
    jumps = []
    for i, block in enumerate(result.blocks[:-1]):
        x = np.full_like(y, block.x1)
        left, right = (nn.fluxes(*nn.eval_block(result.blocks[j], result.coeffs[j], x, y))
                       for j in (i, i + 1))
        # Flux components are J+x, J+y, J-x, J-y in common Cartesian coordinates.
        jumps.extend(np.abs(left[k] - right[k]) for k in (0, 2))
    worst = np.max(jumps, axis=0)
    index = np.argmax(worst)
    return float(worst[index]), float(y[index])


def assess(shape, solutions, models, medians):
    ref = solutions[shape]
    fields = np.stack([ref[k] for k in ("phi", "cp", "cm")], axis=-1)
    current = cost.current_on_reference_edges(ref, *shape, shape)
    rows = []

    def record(method, case, field_error, current_error, prediction):
        rows.append(dict(reference_grid=grid(shape), method=method, case=case,
                         max_rel_l2=field_error, relative_current_error=current_error,
                         predicted_current=prediction, reference_current=current))

    errors = {}
    for size, solution in solutions.items():
        if size[0] > shape[0]:
            continue
        mapped = cost.interpolate_fields(solution, *size, shape)
        value = cost.current_on_reference_edges(solution, *size, shape)
        err = cost.error_metrics(mapped, fields, value, current)
        errors[grid(size)] = err
        record("SG", grid(size), *err, value)

    # Evaluate the same fitted coefficients on both reference grids.
    neural = []
    for seed, result in models.items():
        metrics = nn.evaluate_against_reference(result, dict(ref, current=current))
        neural.append([metrics[k] for k in ("max_rel_l2", "relative_current_error", "predicted_current")])
        record("neural", str(seed), *neural[-1])
    targets = np.median(neural, axis=0)
    # The three component-wise medians need not come from the same seed.
    record("neural", "median", *targets)
    selected = select_grid(errors, targets[0], targets[1])
    neural_time, times = medians
    return rows, dict(reference_grid=grid(shape), field_target=targets[0], current_target=targets[1],
                      selected_grid=selected, neural_median_s=neural_time, sg_median_s=times[selected],
                      neural_over_sg=neural_time / times[selected])


def write_pairs(suffix, rows):
    for destination in (ROOT / "results", ROOT / "tables"):
        destination.mkdir(exist_ok=True)
        with (destination / f"assessment_sensitivity{suffix}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    medians = recorded_medians(ROOT / "results" / "matched_accuracy_efficiency.csv")
    base = nn.residual_benchmark_case()
    solutions = {}
    for nx, ny in ASSESSMENTS + CANDIDATES + ((33, 21),):
        solution = solve_voltage_2d(replace(base, nx=nx, ny=ny), 1.0)
        if not solution["success"]:
            raise RuntimeError(f"SG solver failed for {nx}x{ny}")
        solutions[nx, ny] = solution
        print("Solved SG", grid((nx, ny)), flush=True)

    models = {seed: nn.train_residual_pnp_2d(FULL, base, 1.0, seed) for seed in SEEDS}
    if not all(result.success for result in models.values()):
        raise RuntimeError("A conservative DD solve did not terminate successfully")
    raw, summaries = [], []
    for shape in ASSESSMENTS:
        evaluated, summary = assess(shape, solutions, models, medians)
        raw.extend(evaluated)
        summaries.append(summary)
        print(summary, flush=True)

    # Use the original assessment problem and seed for this separate sampling check.
    jumps = []
    for method in (FULL, "dd_partial_2d_residual", "dd_value_2d_residual", "single_2d_residual"):
        model = models[41] if method == FULL else nn.train_residual_pnp_2d(method, base, 1.0, 41)
        if not model.success:
            raise RuntimeError(f"Neural solver failed for {method}")
        metrics = nn.evaluate_against_reference(model, solutions[ASSESSMENTS[0]])
        peak, location = dense_jump(model)
        jumps.append(dict(method=method, max_rel_l2=metrics["max_rel_l2"],
                          relative_current_error=metrics["relative_current_error"],
                          jump_80=metrics["interface_flux_jump"] if peak is not None else None,
                          jump_2001=peak, extremum_y=location,
                          relative_axial_current_imbalance=metrics["relative_axial_current_imbalance"]))
        print(jumps[-1], flush=True)
    write_pairs("", raw)
    write_pairs("_summary", summaries)
    write_pairs("_jumps", jumps)


if __name__ == "__main__":
    main()
