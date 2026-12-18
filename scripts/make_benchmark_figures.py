#!/usr/bin/env python3
"""Generate manuscript-ready benchmark figures from metric CSV."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "benchmark_metrics.csv"


def label(method):
    return {
        "single_pinn": "single fixed-feature fit",
        "dd_pinn": "value-continuous DD fit",
        "conservative_dd_pinn": "conservative DD fit",
    }[method]


def main():
    if not CSV.exists():
        raise SystemExit(f"Missing {CSV}; run run_benchmarks.py first")
    df = pd.read_csv(CSV)
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4), constrained_layout=True)
    colors = {"single_pinn": "#b44b4b", "dd_pinn": "#d9902f", "conservative_dd_pinn": "#26734d"}
    for method, group in df.groupby("method"):
        group = group.sort_values("debye_ratio")
        x = group["debye_ratio"]
        axes[0].loglog(x, group[["rel_l2_phi", "rel_l2_cp", "rel_l2_cm"]].max(axis=1), marker="o", color=colors[method], label=label(method))
        if method != "single_pinn":
            axes[1].loglog(x, group["max_flux_jump"].clip(lower=1e-16), marker="s", color=colors[method], label=label(method))
        axes[2].semilogx(x, group["train_time_s"], marker="^", color=colors[method], label=label(method))
    axes[0].set_title("Field accuracy")
    axes[0].set_xlabel(r"Screening parameter $\varepsilon$")
    axes[0].set_ylabel("max relative $L_2$ error")
    axes[1].set_title("Interface conservation")
    axes[1].set_xlabel(r"Screening parameter $\varepsilon$")
    axes[1].set_ylabel("max species-flux jump")
    axes[2].set_title("Reference-fit cost")
    axes[2].set_xlabel(r"Screening parameter $\varepsilon$")
    axes[2].set_ylabel("optimizer-only time (s)")
    for ax in axes:
        ax.grid(True, which="both", lw=0.4, alpha=0.45)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(fig_dir / "figure_02_benchmark_summary.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_02_benchmark_summary.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()

