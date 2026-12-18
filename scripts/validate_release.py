#!/usr/bin/env python3
"""Fast structural checks for the archived reproducibility package."""

from __future__ import annotations

import csv
import json
import math
from itertools import product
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
                if isinstance(value, list):
                    raise RuntimeError(f"extra CSV field in {path.relative_to(ROOT)}")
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


def axis_table(name: str, fields: set[str]) -> list[dict]:
    path = ROOT / "results" / f"axis_direct_{name}.csv"
    if (ROOT / "tables" / path.name).read_bytes() != path.read_bytes():
        raise RuntimeError(f"results/table mismatch: {path.name}")
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if set(reader.fieldnames or []) != fields or len(reader.fieldnames) != len(fields):
            raise RuntimeError(f"invalid columns in {path.name}")
        for line, row in enumerate(reader, 2):
            if None in row or any(v in (None, "") for v in row.values()):
                raise RuntimeError(f"incomplete or ragged row in {path.name}:{line}")
            for field in fields - {"width", "coupling", "success"}:
                value = float(row[field])
                if not math.isfinite(value):
                    raise RuntimeError(f"non-finite {field} in {path.name}:{line}")
                if field in {"V", "nz", "nr", "iterations", "nfev"} and not value.is_integer():
                    raise RuntimeError(f"expected integral {field} in {path.name}:{line}")
                if field not in {"V", "inlet", "outlet", "current", "neural", "reference"} and value < 0:
                    raise RuntimeError(f"negative {field} in {path.name}:{line}")
                row[field] = value
            rows.append(row)
    return rows


def check_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=2e-13):
        raise RuntimeError(f"inconsistent {label}: {actual} vs {expected}")


def validate_axis_direct() -> tuple[int, int, int]:
    config = json.loads((ROOT / "config" / "benchmark_cases.json").read_text(encoding="utf-8"))
    axis = config["axisymmetric_direct"]
    fem, net, assessment = axis["fem"], axis["neural"], axis["assessment"]
    voltages, meshes = axis["voltages"], fem["cell_counts"]
    errors = {"V", "current", "current_error", "max_rel_l2", "phi_error", "cp_error", "cm_error"}
    mesh = axis_table("mesh", errors | {
        "nz", "nr", "inlet", "outlet", "iterations", "residual", "cation_imbalance", "anion_imbalance"
    })
    metrics = axis_table("metrics", errors | {
        "width", "coupling", "reference", "success", "nfev", "cost", "optimality", "max_condition",
        "qr_difference", "jump", "displacement_jump", "value_jump", "wall", "potential_wall",
        "variation", "cation_variation", "anion_variation"
    })
    profiles = axis_table("profiles", {"V", "coupling", "z", "neural", "reference"})
    by_mesh = {(r["V"], r["nz"], r["nr"]): r for r in mesh}
    by_run = {(r["V"], r["width"], r["coupling"]): r for r in metrics}
    if len(by_mesh) != len(mesh) or by_mesh.keys() != {(v, *m) for v in voltages for m in meshes}:
        raise RuntimeError("wrong or duplicate axisymmetric FEM cases")
    if len(by_run) != len(metrics) or by_run.keys() != set(product(voltages, net["widths"], net["couplings"])):
        raise RuntimeError("wrong or duplicate axisymmetric neural cases")

    finest = {v: by_mesh[(v, *meshes[-1])] for v in voltages}
    for key, row in by_mesh.items():
        if row["iterations"] > fem["max_newton_steps"] or row["residual"] >= fem["residual_tolerance"]:
            raise RuntimeError(f"FEM convergence check failed at {key}")
        if row["inlet"] * key[0] <= 0 or row["outlet"] * key[0] <= 0:
            raise RuntimeError(f"FEM reaction polarity mismatch at {key}")
        check_close(row["current"], (row["inlet"] + row["outlet"]) / 2, f"FEM end mean at {key}")
        # A species imbalance is bounded by the sum of free residuals, up to assembly roundoff.
        free_nodes = (row["nz"] - 1) * (row["nr"] + 1)
        limit = 2 * math.pi * free_nodes * row["residual"] + 1e-10
        species = row["cation_imbalance"] + row["anion_imbalance"]
        if max(row["cation_imbalance"], row["anion_imbalance"]) > limit:
            raise RuntimeError(f"FEM species imbalance at {key}")
        if abs(row["inlet"] - row["outlet"]) > species + 2e-13:
            raise RuntimeError(f"FEM charge imbalance exceeds species total at {key}")
    for v, row in finest.items():
        check_close(row["max_rel_l2"], 0, f"finest FEM self-comparison for V={v}")
    for key, row in by_run.items():
        if row["success"] != "True" or not 1 <= row["nfev"] <= net["optimizer"]["max_nfev"]:
            raise RuntimeError(f"neural optimizer check failed at {key}")
        if not 1 <= row["max_condition"] <= net["max_condition"] or row["qr_difference"] > net["max_qr_difference"]:
            raise RuntimeError(f"neural basis check failed at {key}")
        check_close(row["reference"], finest[row["V"]]["current"], f"FEM reference at {key}")
    for row in mesh + metrics:
        ref = finest[row["V"]]["current"]
        check_close(row["current_error"], abs(row["current"] / ref - 1), "relative current error")
        worst = max(row["phi_error"], row["cp_error"], row["cm_error"])
        check_close(row["max_rel_l2"], worst, "maximum relative field error")

    samples = assessment["section_midpoints"]
    pairs = list(product(voltages, net["couplings"]))
    if len(profiles) != samples * len(pairs):
        raise RuntimeError("wrong number of axisymmetric profile samples")
    for v, coupling in pairs:
        series = [r for r in profiles if r["V"] == v and r["coupling"] == coupling]
        key = (v, assessment["profiles_width"], coupling)
        if len(series) != samples:
            raise RuntimeError(f"incomplete profile at {key}")
        for i, point in enumerate(series):
            check_close(point["z"], (i + 0.5) / samples, f"profile midpoint at {key}")
            check_close(point["reference"], finest[v]["current"], f"profile FEM reference at {key}")
        mean = math.fsum(p["neural"] for p in series) / samples
        check_close(by_run[key]["current"], mean, f"profile mean at {key}")
        variation = max(abs(p["neural"] - mean) for p in series) / abs(mean)
        check_close(by_run[key]["variation"], variation, f"profile variation at {key}")
    return len(mesh), len(metrics), len(profiles)


def main() -> None:
    n_json = validate_json()
    n_csv = validate_csv()
    validate_stiffness()
    validate_configuration_alignment()
    validate_current_metrics()
    n_fem, n_runs, n_profiles = validate_axis_direct()
    print(f"release validation passed: {n_json} JSON files, {n_csv} result CSV files, "
          f"60 stiffness cases, {n_fem} axisymmetric FEM solves, "
          f"{n_runs} axisymmetric neural cases, {n_profiles} profile samples")


if __name__ == "__main__":
    main()
