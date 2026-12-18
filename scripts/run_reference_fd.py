#!/usr/bin/env python3
"""Run finite-difference reference convergence study."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.reference_fd import convergence_study


def main():
    rows = convergence_study()
    for out_dir in [ROOT / "results", ROOT / "tables"]:
        out_dir.mkdir(exist_ok=True)
        with (out_dir / "reference_fd_convergence.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {len(rows)} convergence rows")


if __name__ == "__main__":
    main()

