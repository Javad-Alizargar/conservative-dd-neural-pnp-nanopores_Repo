#!/usr/bin/env python3
"""Run repeated-seed robustness sweeps for core neural benchmarks."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.random_feature_pnp import evaluate, train_case
from src.sg_neural_surrogate import run_snapshot_case


SEEDS = list(range(7, 27))
MANUFACTURED_METHODS = ["dd_pinn", "dd_value_displacement", "dd_value_species_gradient", "conservative_dd_pinn"]
SG_METHODS = ["dd_value_snapshot", "conservative_dd_snapshot"]


def main():
    result_dir = ROOT / "results"
    table_dir = ROOT / "tables"
    result_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    rows = []

    for seed in SEEDS:
        for method in MANUFACTURED_METHODS:
            model, theta, opt, train_time, interfaces = train_case(method, debye=0.035, seed=seed)
            metrics = evaluate(model, theta, interfaces)
            rows.append(
                {
                    "benchmark": "manufactured_stiff",
                    "seed": seed,
                    "method": method,
                    "case": "debye_0.035",
                    "max_rel_l2": max(metrics["rel_l2_phi"], metrics["rel_l2_cp"], metrics["rel_l2_cm"]),
                    "max_flux_jump": metrics["max_flux_jump"],
                    "max_value_jump": metrics["max_value_jump"],
                    "max_displacement_jump": metrics["max_displacement_jump"],
                    "time_s": train_time,
                }
            )

        sg_rows, _, _ = run_snapshot_case(voltage=2.0, methods=SG_METHODS, seed=seed)
        for row in sg_rows:
            rows.append(
                {
                    "benchmark": "sg_snapshot",
                    "seed": seed,
                    "method": row["method"],
                    "case": "voltage_2",
                    "max_rel_l2": max(row["rel_l2_phi"], row["rel_l2_cp"], row["rel_l2_cm"]),
                    "max_flux_jump": row["max_flux_jump"],
                    "max_value_jump": row["max_value_jump"],
                    "max_displacement_jump": "",
                    "time_s": row["fit_time_s"],
                }
            )

    fieldnames = list(rows[0].keys())
    for out in [result_dir / "statistical_robustness.csv", table_dir / "statistical_robustness.csv"]:
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {len(rows)} robustness rows")


if __name__ == "__main__":
    main()

