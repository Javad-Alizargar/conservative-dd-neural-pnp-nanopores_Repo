#!/usr/bin/env python3
"""Run the tapered-axisymmetric manufactured neural PNP benchmark."""

from __future__ import annotations

import csv
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.axisymmetric_pnp import evaluate, train_axisymmetric_snapshot


def main():
    result_dir = ROOT / "results"
    table_dir = ROOT / "tables"
    result_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    experiments = [("single", 1), ("value", 3), ("conservative", 3), ("conservative", 2), ("conservative", 5)]
    rows, models = [], {}
    for method, subdomains in experiments:
        print(f"axisymmetric method={method} subdomains={subdomains}", flush=True)
        result = train_axisymmetric_snapshot(method=method, n_subdomains=subdomains)
        row = evaluate(result)
        rows.append(row)
        models[f"{method}_{subdomains}"] = result
        print(row, flush=True)
    fieldnames = list(rows[0].keys())
    for path in [result_dir / "axisymmetric_pnp_metrics.csv", table_dir / "axisymmetric_pnp_metrics.csv"]:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with (result_dir / "axisymmetric_pnp_models.pkl").open("wb") as handle:
        pickle.dump(models, handle)


if __name__ == "__main__":
    main()
