#!/usr/bin/env python3
"""Run non-manufactured SG finite-volume ion-current rectification benchmark."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sg_pnp import PNPCase, voltage_sweep


def serializable_state(state):
    return {name: values.tolist() for name, values in state.items()}


def main():
    result_dir = ROOT / "results"
    table_dir = ROOT / "tables"
    result_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    case = PNPCase()
    voltages = np.array([-4.0, -3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0, 4.0])
    rows, states = voltage_sweep(case, voltages)
    fieldnames = list(rows[0].keys())
    for out in [result_dir / "sg_rectification_iv.csv", table_dir / "sg_rectification_iv.csv"]:
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    selected = {str(v): serializable_state(states[v]) for v in [-4.0, -2.0, 2.0, 4.0]}
    (result_dir / "sg_rectification_fields.json").write_text(json.dumps(selected), encoding="utf-8")
    print(f"wrote {len(rows)} I-V rows")


if __name__ == "__main__":
    main()

