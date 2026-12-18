#!/usr/bin/env python3
"""Fast structural checks for the archived reproducibility package."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def validate_json() -> int:
    count = 0
    for path in sorted((ROOT / "results").glob("*.json")):
        json.loads(path.read_text(encoding="utf-8"))
        count += 1
    return count


def validate_csv() -> int:
    count = 0
    for path in sorted((ROOT / "results").glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise RuntimeError(f"empty result table: {path.relative_to(ROOT)}")
        for row in rows:
            for value in row.values():
                if value in {None, "", "True", "False"}:
                    continue
                try:
                    number = float(value)
                except ValueError:
                    continue
                if not math.isfinite(number):
                    raise RuntimeError(f"non-finite value in {path.relative_to(ROOT)}")
        table_copy = ROOT / "tables" / path.name
        if table_copy.exists() and path.read_bytes() != table_copy.read_bytes():
            raise RuntimeError(f"results/table mismatch: {path.name}")
        count += 1
    return count


def validate_stiffness() -> None:
    path = ROOT / "results" / "residual_stiffness_sweep.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    keys = {(row["debye"], row["seed"], row["method"]) for row in rows}
    if len(rows) != 60 or len(keys) != 60:
        raise RuntimeError("stiffness sweep must contain 60 unique cases")


def validate_configuration_alignment() -> None:
    config = json.loads((ROOT / "config" / "benchmark_cases.json").read_text(encoding="utf-8"))
    stiffness = config["residual_stiffness_sweep"]
    if stiffness["charge"]["center"] != [0.34, 0.50]:
        raise RuntimeError("stiffness charge center must match PNP2DCase defaults")
    if "field_failure_rate" not in stiffness["diagnostics"]:
        raise RuntimeError("stiffness diagnostics must include field_failure_rate")
    current_specs = [
        config["sg_2d_reference"]["cross_section_quadrature"],
        config["residual_trained_2d_pnp"]["diagnostics"]["current_comparison"],
        config["matched_accuracy_efficiency"]["current_comparison"],
        config["sg_grid_refinement"]["comparison"],
    ]
    if any("trapezoidal" not in specification or "wall" not in specification for specification in current_specs):
        raise RuntimeError("all 2D current specifications must document trapezoidal wall weights")


def validate_current_metrics() -> None:
    path = ROOT / "results" / "residual_2d_pnp_metrics.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if "relative_current_error" not in rows[0]:
        raise RuntimeError("residual metrics must include relative_current_error")
    for row in rows:
        if row.get("log_guard_active") != "False":
            raise RuntimeError(f"log-concentration guard was not recorded inactive for {row['method']}")
        predicted = float(row["predicted_current"])
        reference = float(row["reference_current"])
        reported = float(row["relative_current_error"])
        expected = abs(predicted - reference) / max(abs(reference), 1e-14)
        if not math.isclose(reported, expected, rel_tol=2e-13, abs_tol=1e-15):
            raise RuntimeError(f"inconsistent current error for {row['method']}")

    matched = json.loads((ROOT / "results" / "matched_accuracy_efficiency_summary.json").read_text(encoding="utf-8"))
    if matched.get("reference_grid") != "27x17" or "current_mapping" not in matched:
        raise RuntimeError("matched-cost summary must document the common current mapping")
    refinement = json.loads((ROOT / "results" / "sg_grid_refinement_summary.json").read_text(encoding="utf-8"))
    if "field_comparison" not in refinement or "current_comparison" not in refinement:
        raise RuntimeError("SG refinement summary must document both field and current mappings")

    stiffness_path = ROOT / "results" / "residual_stiffness_sweep.csv"
    with stiffness_path.open(newline="", encoding="utf-8") as handle:
        stiffness_rows = list(csv.DictReader(handle))
    if any(row.get("log_guard_active") != "False" for row in stiffness_rows):
        raise RuntimeError("all stiffness runs must record the log-concentration guard as inactive")


def main() -> None:
    n_json = validate_json()
    n_csv = validate_csv()
    validate_stiffness()
    validate_configuration_alignment()
    validate_current_metrics()
    print(f"release validation passed: {n_json} JSON files, {n_csv} result CSV files, 60 stiffness cases")


if __name__ == "__main__":
    main()
