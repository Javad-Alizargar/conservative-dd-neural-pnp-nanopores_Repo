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


def main() -> None:
    n_json = validate_json()
    n_csv = validate_csv()
    validate_stiffness()
    print(f"release validation passed: {n_json} JSON files, {n_csv} result CSV files, 60 stiffness cases")


if __name__ == "__main__":
    main()
