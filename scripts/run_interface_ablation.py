#!/usr/bin/env python3
"""Run interface-constraint ablation benchmarks."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.random_feature_pnp import evaluate, train_case


METHODS = [
    "dd_pinn",
    "dd_value_displacement",
    "dd_value_species_gradient",
    "conservative_dd_pinn",
]
METHOD_LABELS = {
    "dd_pinn": "value continuity",
    "dd_value_displacement": "value + displacement",
    "dd_value_species_gradient": "value + species gradients",
    "conservative_dd_pinn": "full conservative",
}
DEBYE_CASES = [0.08, 0.05, 0.035]


def main():
    result_dir = ROOT / "results"
    table_dir = ROOT / "tables"
    result_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    rows = []
    for debye in DEBYE_CASES:
        for method in METHODS:
            print(f"ablation method={method} debye={debye}")
            model, theta, opt, train_time, interfaces = train_case(method, debye)
            metrics = evaluate(model, theta, interfaces)
            row = {
                "method": method,
                "method_label": METHOD_LABELS[method],
                "debye_ratio": debye,
                "success": opt["success"] if isinstance(opt, dict) else opt.success,
                "nfev": opt["nfev"] if isinstance(opt, dict) else opt.nfev,
                "cost": opt["cost"] if isinstance(opt, dict) else opt.cost,
                "train_time_s": train_time,
                **metrics,
            }
            rows.append(row)
            (result_dir / f"ablation_{method}_debye_{debye:.3f}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")

    fieldnames = list(rows[0].keys())
    for out in [result_dir / "interface_ablation_metrics.csv", table_dir / "interface_ablation_metrics.csv"]:
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {len(rows)} ablation rows")


if __name__ == "__main__":
    main()

