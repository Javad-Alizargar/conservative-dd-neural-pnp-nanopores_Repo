#!/usr/bin/env python3
"""Run inverse fixed-charge recovery benchmark."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inverse_charge import run_inverse_benchmark


def main():
    result_dir = ROOT / "results"
    table_dir = ROOT / "tables"
    result_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    rows, curves = run_inverse_benchmark()
    for out in [result_dir / "inverse_charge_metrics.csv", table_dir / "inverse_charge_metrics.csv"]:
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (result_dir / "inverse_charge_curves.json").write_text(json.dumps(curves), encoding="utf-8")
    print(f"wrote {len(rows)} inverse recovery rows")


if __name__ == "__main__":
    main()

