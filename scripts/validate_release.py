#!/usr/bin/env python3
"""Fast structural checks for the archived reproducibility package."""

from __future__ import annotations

import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import median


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


def paired_table(name: str, fields: set[str]) -> list[dict]:
    """Require identical result and table copies with full, finite numeric columns."""
    path = ROOT / "results" / f"{name}.csv"
    if (ROOT / "tables" / path.name).read_bytes() != path.read_bytes():
        raise RuntimeError(f"results/table mismatch: {path.name}")
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if set(reader.fieldnames or []) != fields or len(reader.fieldnames) != len(fields):
            raise RuntimeError(f"invalid columns in {path.name}")
        for line, row in enumerate(reader, 2):
            empty = set()
            if name == "assessment_sensitivity_jumps" and row.get("method") == "single_2d_residual":
                empty = {"jump_80", "jump_2001", "extremum_y"}
            if None in row or None in row.values() or {k for k, v in row.items() if v == ""} != empty:
                raise RuntimeError(f"incomplete or ragged row in {path.name}:{line}")
            text = {"width", "coupling", "success", "flipped_diagonal", "case", "treatment",
                    "method", "reference_grid", "selected_grid"}
            signed = {"V", "inlet", "outlet", "current", "neural", "reference", "I", "mean",
                      "mean_dense", "predicted_current", "reference_current"}
            for field in fields - text - empty:
                value = float(row[field])
                if not math.isfinite(value):
                    raise RuntimeError(f"non-finite {field} in {path.name}:{line}")
                if field in {"V", "nz", "nr", "Nz", "Nr", "iterations", "nfev"} and not value.is_integer():
                    raise RuntimeError(f"expected integral {field} in {path.name}:{line}")
                if field not in signed and value < 0:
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
    mesh = paired_table("axis_direct_mesh", errors | {
        "nz", "nr", "inlet", "outlet", "iterations", "residual", "cation_imbalance", "anion_imbalance"
    })
    metrics = paired_table("axis_direct_metrics", errors | {
        "width", "coupling", "reference", "success", "nfev", "cost", "optimality", "max_condition",
        "qr_difference", "jump", "displacement_jump", "value_jump", "wall", "potential_wall",
        "variation", "cation_variation", "anion_variation"
    })
    profiles = paired_table("axis_direct_profiles", {"V", "coupling", "z", "neural", "reference"})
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


def cases(name, keys, metrics, expected):
    rows = paired_table(name, set(keys) | set(metrics.split()))
    index = {tuple(row[key] for key in keys): row for row in rows}
    if len(index) != len(rows) or index.keys() != set(expected):
        raise RuntimeError(f"wrong or duplicate cases in {name}")
    return index


def archived_rows(name):
    with (ROOT / "results" / f"{name}.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate_axis_sensitivity() -> int:
    axis = json.loads((ROOT / "config" / "benchmark_cases.json").read_text())["axisymmetric_direct"]
    net = axis["neural"]
    voltages = (1, -1)
    shapes = {"baseline": (0.15, 0.18), "larger_taper": (0.20, 0.18),
              "stronger_screening": (0.15, 0.10)}
    mesh = cases("axis_sensitivity_mesh", ("V", "Nz", "Nr", "flipped_diagonal"), "I end_gap residual",
                 ((v, n, n // 2, flip) for v, n, flip in product(voltages, (96, 192, 240), ("True", "False"))))
    refinement = cases("axis_sensitivity_refinement", ("taper", "epsilon", "V", "Nz", "Nr"),
                       "I end_gap residual", ((*shapes[name], v, n, n // 2)
                       for name, v, n in product(shapes, voltages, (48, 96, 192)) if name != "baseline"))
    treatments = ("values", "full", "joint_gradients")
    metrics = cases("axis_sensitivity_metrics", ("case", "V", "treatment"),
                    "amplitude epsilon reference success max_field mean relative_current variation jump wall "
                    "nfev max_condition qr_difference cost optimality displacement_jump value_jump "
                    "potential_wall cation_variation anion_variation",
                    ((name, v, t) for name, v, t in product(shapes, voltages, treatments)
                     if name == "baseline" or t != "joint_gradients"))
    sampling = cases("axis_sensitivity_sampling", ("V", "width", "coupling"),
                     "reference current current_error variation jump wall max_rel_l2 mean_dense "
                     "variation_dense z_max species_dense max_at_edges dense_mean_error",
                     product(voltages, ("broad", "narrow"), ("values", "full")))

    for row in [*mesh.values(), *refinement.values()]:
        free = (row["Nz"] - 1) * (row["Nr"] + 1)
        if row["I"] * row["V"] <= 0 or row["residual"] >= axis["fem"]["residual_tolerance"]:
            raise RuntimeError("invalid sensitivity FEM polarity or residual")
        if row["end_gap"] > 4 * math.pi * free * row["residual"] + 2e-10:
            raise RuntimeError("FEM end gap exceeds residual bound")
    for row in archived_rows("axis_direct_mesh"):
        v, nz, nr = (float(row[k]) for k in ("V", "nz", "nr"))
        if (v, nz, nr, "False") in mesh:
            check_close(mesh[v, nz, nr, "False"]["I"], float(row["current"]), "shared FEM mesh")

    for (name, v, treatment), row in metrics.items():
        if (row["amplitude"], row["epsilon"]) != shapes[name]:
            raise RuntimeError(f"incorrect taper or screening parameter in {name}")
        ref = (mesh[v, 192, 96, "False"] if name == "baseline"
               else refinement[(*shapes[name], v, 192, 96)])["I"]
        check_close(row["reference"], ref, f"192x96 FEM current for {name} at V={v}")
        check_close(row["relative_current"], abs(row["mean"] / ref - 1), f"{name} current error")
        if (row["success"] != "True" or not 1 <= row["nfev"] <= net["optimizer"]["max_nfev"]
                or not 1 <= row["max_condition"] <= net["max_condition"]
                or row["qr_difference"] > net["max_qr_difference"]):
            raise RuntimeError(f"optimizer or basis check failed for {name}, {v}, {treatment}")
        if name == "baseline" and treatment != "joint_gradients":
            original = sampling[v, "broad", treatment]
            check_close(row["mean"], original["current"], "baseline mean current")
            check_close(row["max_field"], original["max_rel_l2"], "baseline field error")
            for field in ("jump", "wall", "variation"):
                check_close(row[field], original[field], f"baseline {field}")

    direct = {(int(r["V"]), r["width"], r["coupling"]): r for r in archived_rows("axis_direct_metrics")}
    for key, row in sampling.items():
        for field in ("reference", "current", "current_error", "variation", "jump", "wall", "max_rel_l2"):
            check_close(row[field], float(direct[key][field]), f"sampling baseline {field} for {key}")
        check_close(row["dense_mean_error"], abs(row["mean_dense"] / row["reference"] - 1),
                    f"dense current error for {key}")
        index = row["z_max"] * 1200 - 0.5
        if not 0 <= round(index) < 1200:
            raise RuntimeError(f"dense extremum outside axial domain at {key}")
        check_close(index, round(index), f"dense section midpoint for {key}")
    return len(mesh) + len(refinement) + len(metrics) + len(sampling)


def validate_assessment_sensitivity() -> int:
    grids = ("27x17", "41x25")
    candidates = ("13x9", "17x11", "21x13", "25x15")
    seeds = ("41", "42", "43")
    expected = set(product(grids, ["SG"], (*candidates, grids[0])))
    expected.update(product([grids[1]], ["SG"], ("33x21", grids[1])))
    expected.update(product(grids, ["neural"], (*seeds, "median")))
    raw = cases("assessment_sensitivity", ("reference_grid", "method", "case"),
                "max_rel_l2 relative_current_error predicted_current reference_current", expected)
    summary = cases("assessment_sensitivity_summary", ("reference_grid",),
                    "field_target current_target selected_grid neural_median_s sg_median_s neural_over_sg",
                    product(grids))
    methods = ("dd_conservative", "dd_partial", "dd_value", "single")
    jumps = cases("assessment_sensitivity_jumps", ("method",), "max_rel_l2 relative_current_error "
                  "jump_80 jump_2001 extremum_y relative_axial_current_imbalance",
                  ((f"{m}_2d_residual",) for m in methods))

    times = {}
    for row in archived_rows("matched_accuracy_efficiency"):
        samples = json.loads(row["wall_time_repeats_s"])
        is_sg = row["solver"] == "SG finite volume"
        case = row["case"] if is_sg else row["replicate"].partition(";")[0].removeprefix("seed ")
        if (case in times or case not in (candidates if is_sg else seeds) or len(samples) != (7 if is_sg else 3)
                or not all(math.isfinite(t) and t > 0 for t in samples)):
            raise RuntimeError(f"invalid archived timings for {case}")
        times[case] = samples
    if set(times) != set(candidates + seeds):
        raise RuntimeError("incomplete matched-cost timings")
    neural_median = median(t for seed in seeds for t in times[seed])
    for (grid, method, case), row in raw.items():
        ref = raw[grid, "SG", grid]["predicted_current"]
        check_close(row["reference_current"], ref, f"common reference for {grid}")
        if case != "median":
            check_close(row["relative_current_error"], abs(row["predicted_current"] / ref - 1),
                        f"mapped current error for {grid}, {method}, {case}")
    for (grid,), row in summary.items():
        check_close(raw[grid, "SG", grid]["max_rel_l2"], 0, f"self-comparison at {grid}")
        targets = raw[grid, "neural", "median"]
        for field in ("max_rel_l2", "relative_current_error", "predicted_current"):
            expected_median = median(raw[grid, "neural", seed][field] for seed in seeds)
            check_close(targets[field], expected_median, f"neural median {field} for {grid}")
        check_close(row["field_target"], targets["max_rel_l2"], "field target")
        check_close(row["current_target"], targets["relative_current_error"], "current target")
        eligible = [case for case in candidates
                    if raw[grid, "SG", case]["max_rel_l2"] <= targets["max_rel_l2"]
                    and raw[grid, "SG", case]["relative_current_error"] <= targets["relative_current_error"]]
        if not eligible or row["selected_grid"] != eligible[0]:
            raise RuntimeError(f"wrong coarsest SG grid at {grid}")
        sg_median = median(times[eligible[0]])
        check_close(row["neural_median_s"], neural_median, "pooled neural time")
        check_close(row["sg_median_s"], sg_median, "selected SG time")
        check_close(row["neural_over_sg"], neural_median / sg_median, f"solver time ratio for {grid}")

    original = {r["method"]: r for r in archived_rows("residual_2d_pnp_metrics")}
    for (method,), row in jumps.items():
        for field in ("max_rel_l2", "relative_current_error", "relative_axial_current_imbalance"):
            check_close(row[field], float(original[method][field]), f"rectangular {method} {field}")
        if method != "single_2d_residual":
            check_close(row["jump_80"], float(original[method]["interface_flux_jump"]), f"{method} jump")
            if row["extremum_y"] > 1:
                raise RuntimeError(f"jump extremum outside wall interval for {method}")
            index = row["extremum_y"] * 2000
            check_close(index, round(index), f"wall-inclusive interface point for {method}")
    return len(raw) + len(summary) + len(jumps)


def main() -> None:
    n_json = validate_json()
    n_csv = validate_csv()
    validate_stiffness()
    validate_configuration_alignment()
    validate_current_metrics()
    n_fem, n_runs, n_profiles = validate_axis_direct()
    n_axis = validate_axis_sensitivity()
    n_rectangular = validate_assessment_sensitivity()
    print(f"release validation passed: {n_json} JSON files, {n_csv} result CSV files, "
          f"60 stiffness cases, {n_fem} axisymmetric FEM solves, "
          f"{n_runs} axisymmetric neural cases, {n_profiles} profile samples, "
          f"{n_axis} axisymmetric and {n_rectangular} rectangular sensitivity rows")


if __name__ == "__main__":
    main()
