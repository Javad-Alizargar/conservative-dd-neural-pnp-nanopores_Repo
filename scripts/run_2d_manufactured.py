#!/usr/bin/env python3
"""Run compact 2D manufactured PNP-style benchmark."""

from __future__ import annotations

import csv
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.manufactured_2d import evaluate_method


def main():
    result_dir = ROOT / "results"
    table_dir = ROOT / "tables"
    result_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    rows = []
    fits = {}
    for method in ["single_2d", "dd_value_2d", "conservative_dd_2d"]:
        row, fit = evaluate_method(method, seed=13)
        rows.append(row)
        fits[method] = fit
    for out in [result_dir / "manufactured_2d_metrics.csv", table_dir / "manufactured_2d_metrics.csv"]:
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with (result_dir / "manufactured_2d_fits.pkl").open("wb") as handle:
        pickle.dump(fits, handle)
    print(f"wrote {len(rows)} 2D benchmark rows")


if __name__ == "__main__":
    main()

