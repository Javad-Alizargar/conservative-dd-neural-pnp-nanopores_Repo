#!/usr/bin/env python3
"""Run the final 2D residual-trained stiffness sweep for the CAMWA revision."""

from __future__ import annotations

import csv
import json
import os
import pickle
import sys
from pathlib import Path

# Fix the threading configuration for future replays. The original sweep did
# not record thread limits, so its timings are excluded from the comparison.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.residual_pnp_2d import evaluate_against_reference, train_residual_pnp_2d
from src.sg_pnp_2d import PNP2DCase, solve_voltage_2d


def charged_pore_case(debye):
    return PNP2DCase(debye=debye)


def reference_state(case, voltage):
    sol = solve_voltage_2d(case, voltage)
    ref = {k: sol[k].tolist() for k in ["phi", "cp", "cm", "rho_fixed"]}
    ref["current"] = float(sol["current"])
    ref["residual_norm"] = float(sol["residual_norm"])
    ref["axial_current_imbalance"] = float(sol["axial_current_imbalance"])
    return ref


def main():
    result_dir = ROOT / "results"
    table_dir = ROOT / "tables"
    result_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    voltage = 1.0
    debyes = [0.30, 0.20, 0.15, 0.10]
    seeds = [41, 42, 43, 44, 45]
    methods = ["single_2d_residual", "dd_value_2d_residual", "dd_conservative_2d_residual"]
    rows = []
    csv_path = result_dir / "residual_stiffness_sweep.csv"
    table_csv_path = table_dir / "residual_stiffness_sweep.csv"
    refs = {}
    models = {}
    for debye in debyes:
        case = charged_pore_case(debye)
        ref = reference_state(case, voltage)
        refs[str(debye)] = ref
        for seed in seeds:
            for method in methods:
                result = train_residual_pnp_2d(method, case=case, voltage=voltage, seed=seed, max_nfev=35, sample_scale=0.32)
                row = evaluate_against_reference(result, ref)
                row["debye"] = debye
                row["seed"] = seed
                row["relative_current_error"] = abs(row["predicted_current"] - row["reference_current"]) / max(abs(row["reference_current"]), 1e-14)
                row["flux_failure"] = row["interface_flux_jump"] > 1.0
                row["field_failure"] = row["max_rel_l2"] > 0.2
                rows.append(row)
                if seed == seeds[0]:
                    models[f"{method}_debye_{debye}"] = result
                print(method, "debye", debye, "seed", seed, row)
    fieldnames = list(rows[0].keys())
    for out in [csv_path, table_csv_path]:
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (result_dir / "residual_stiffness_references.json").write_text(json.dumps(refs), encoding="utf-8")
    with (result_dir / "residual_stiffness_models.pkl").open("wb") as handle:
        pickle.dump(models, handle)


if __name__ == "__main__":
    main()
