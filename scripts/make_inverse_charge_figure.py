#!/usr/bin/env python3
"""Generate inverse fixed-charge recovery figure and table."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    "amplitude_only": "amplitude only",
    "amplitude_center_width": "amplitude + center + width",
}
COLORS = {
    "amplitude_only": "#b4553a",
    "amplitude_center_width": "#25734d",
}


def main():
    metrics_path = ROOT / "results" / "inverse_charge_metrics.csv"
    curves_path = ROOT / "results" / "inverse_charge_curves.json"
    if not metrics_path.exists() or not curves_path.exists():
        raise SystemExit("Run run_inverse_charge.py first")
    df = pd.read_csv(metrics_path)
    curves = json.loads(curves_path.read_text())
    fig_dir = ROOT / "figures"
    table_dir = ROOT / "tables"
    fig_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.5), constrained_layout=True)
    axes[0].plot(curves["validation_voltages"], curves["clean_validation"], color="#111111", lw=1.8, label="true SG")
    axes[0].scatter(curves["sparse_voltages"], curves["observed_sparse"],
                    edgecolors="#111111", facecolors="none", linewidths=1.3, s=96,
                    marker="o", zorder=5, label="sparse noisy data")
    for mode in ["amplitude_only", "amplitude_center_width"]:
        axes[0].plot(curves["validation_voltages"], curves[mode], color=COLORS[mode],
                     marker="s" if mode == "amplitude_only" else "^", markersize=4.5,
                     lw=1.1, label=LABELS[mode])
    axes[0].set_title("Sparse I-V inversion")
    axes[0].set_xlabel("voltage")
    axes[0].set_ylabel("current")
    axes[0].grid(True, lw=0.4, alpha=0.45)
    axes[0].legend(frameon=False, fontsize=7)

    axes[1].plot(curves["charge_x"], curves["true_charge"], color="#111111", lw=1.8, label="true charge")
    axes[1].plot(curves["charge_x"], curves["prior_charge"], color="#777777", lw=1.0, ls=":", label="prior charge")
    for mode in ["amplitude_only", "amplitude_center_width"]:
        axes[1].plot(curves["charge_x"], curves[f"charge_{mode}"], color=COLORS[mode], lw=1.1,
                     label="all three fitted" if mode == "amplitude_center_width" else LABELS[mode])
    axes[1].set_title("Recovered fixed charge")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    axes[1].set_xlabel("axial coordinate")
    axes[1].set_ylabel("fixed charge")
    axes[1].grid(True, lw=0.4, alpha=0.45)

    x = range(len(df))
    axes[2].bar([i - 0.18 for i in x], df["relative_error_amplitude"], width=0.18, label="amplitude", color="#225ea8")
    axes[2].bar(x, df["relative_error_center"], width=0.18, label="center", color="#d99b2b")
    axes[2].bar([i + 0.18 for i in x], df["relative_error_width"], width=0.18, label="width", color="#25734d")
    axes[2].set_xticks(list(x))
    axes[2].set_xticklabels([LABELS[m] for m in df["mode"]], rotation=20, ha="right")
    axes[2].set_yscale("log")
    axes[2].set_title("Parameter error")
    axes[2].set_ylabel("relative error")
    axes[2].grid(True, which="both", axis="y", lw=0.4, alpha=0.45)
    axes[2].legend(frameon=False, fontsize=7)

    fig.savefig(fig_dir / "figure_09_inverse_charge_recovery.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_09_inverse_charge_recovery.png", dpi=300, bbox_inches="tight")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Inverse fixed-charge recovery from four sparse noisy SG finite-volume current observations.}",
        r"\label{tab:inverse_charge_recovery}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Mode & amplitude & center & width & clean sweep RMSE & cost \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{LABELS[r['mode']]} & {r['amplitude']:.3f} & {r['center']:.3f} & {r['width']:.3f} & "
            f"{r['validation_rmse']:.2e} & {r['cost']:.2e} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    for out in [table_dir / "table_inverse_charge_recovery.tex"]:
        out.parent.mkdir(exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
