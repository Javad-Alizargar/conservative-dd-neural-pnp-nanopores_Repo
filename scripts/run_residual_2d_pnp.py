#!/usr/bin/env python3
"""Run residual-trained 2D neural PNP benchmark against SG reference."""

from __future__ import annotations

import csv
import json
import os
import pickle
import sys
from pathlib import Path

# Set thread counts before SciPy or NumPy initializes its numerical libraries.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.residual_pnp_2d import evaluate_against_reference, residual_benchmark_case, train_residual_pnp_2d
from src.sg_pnp_2d import solve_voltage_2d


def main():
    result_dir = ROOT / "results"
    table_dir = ROOT / "tables"
    result_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    voltage = 1.0
    case = residual_benchmark_case()
    sg = solve_voltage_2d(case, voltage)
    reference = {k: sg[k].tolist() for k in ["phi", "cp", "cm", "rho_fixed"]}
    reference["current"] = float(sg["current"])
    (result_dir / "residual_2d_pnp_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    methods = [
        "single_2d_residual",
        "dd_value_2d_residual",
        "dd_partial_2d_residual",
        "dd_conservative_2d_residual",
    ]
    rows = []
    trained = {}
    for method in methods:
        result = train_residual_pnp_2d(method, case=case, voltage=voltage)
        trained[method] = result
        rows.append(evaluate_against_reference(result, reference))
        print(method, rows[-1])
    fieldnames = list(rows[0].keys())
    for out in [result_dir / "residual_2d_pnp_metrics.csv", table_dir / "residual_2d_pnp_metrics.csv"]:
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with (result_dir / "residual_2d_pnp_models.pkl").open("wb") as handle:
        pickle.dump(trained, handle)


if __name__ == "__main__":
    main()
