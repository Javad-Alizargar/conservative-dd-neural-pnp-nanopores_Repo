#!/usr/bin/env python3
"""Run neural snapshot benchmark against SG finite-volume solution."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sg_neural_surrogate import run_snapshot_case


def main():
    result_dir = ROOT / "results"
    table_dir = ROOT / "tables"
    result_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    rows, predictions, reference = run_snapshot_case(voltage=2.0)
    for out in [result_dir / "sg_neural_snapshot_metrics.csv", table_dir / "sg_neural_snapshot_metrics.csv"]:
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (result_dir / "sg_neural_snapshot_predictions.json").write_text(json.dumps({"reference": reference, "predictions": predictions}), encoding="utf-8")
    print(f"wrote {len(rows)} SG-neural rows")


if __name__ == "__main__":
    main()
