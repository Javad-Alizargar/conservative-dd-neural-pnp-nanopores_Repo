#!/usr/bin/env python3
"""Run SG finite-volume voltage-generalization surrogate benchmark."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sg_param_surrogate import run_param_generalization


def main():
    result_dir = ROOT / "results"
    table_dir = ROOT / "tables"
    result_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    rows, predictions, reference = run_param_generalization()
    for out in [result_dir / "sg_param_generalization_metrics.csv", table_dir / "sg_param_generalization_metrics.csv"]:
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (result_dir / "sg_param_generalization_predictions.json").write_text(
        json.dumps({"reference": reference, "predictions": predictions}), encoding="utf-8"
    )
    print(f"wrote {len(rows)} SG parameter-generalization rows")


if __name__ == "__main__":
    main()

