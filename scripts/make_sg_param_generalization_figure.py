#!/usr/bin/env python3
"""Generate SG voltage-generalization figure and table."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    "single_param": "single parametric",
    "dd_value_param": "DD value parametric",
    "conservative_dd_param": "derivative-supervised DD",
}
COLORS = {
    "single_param": "#b4553a",
    "dd_value_param": "#d99b2b",
    "conservative_dd_param": "#25734d",
}


def main():
    metrics_path = ROOT / "results" / "sg_param_generalization_metrics.csv"
    pred_path = ROOT / "results" / "sg_param_generalization_predictions.json"
    if not metrics_path.exists() or not pred_path.exists():
        raise SystemExit("Run run_sg_param_generalization.py first")
    df = pd.read_csv(metrics_path)
    payload = json.loads(pred_path.read_text())
    fig_dir = ROOT / "figures"
    table_dir = ROOT / "tables"
    fig_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.45), constrained_layout=True)
    for method, group in df.groupby("method"):
        group = group.sort_values("voltage")
        max_l2 = group[["rel_l2_phi", "rel_l2_cp", "rel_l2_cm"]].max(axis=1)
        axes[0].semilogy(group["voltage"], max_l2, marker="o", color=COLORS[method], label=LABELS[method])
        axes[1].semilogy(group["voltage"], group["relative_current_error"].clip(lower=1e-16), marker="s", color=COLORS[method])
        if method != "single_param":
            axes[2].semilogy(group["voltage"], group["max_flux_jump"], marker="^", color=COLORS[method])
    axes[0].set_title("Unseen-voltage field error")
    axes[0].set_ylabel("max relative $L_2$")
    axes[1].set_title("Current prediction")
    axes[1].set_ylabel("relative current error")
    axes[2].set_title("Interface conservation")
    axes[2].set_ylabel("max flux jump")
    for ax in axes:
        ax.set_xlabel("test voltage")
        ax.grid(True, which="both", lw=0.4, alpha=0.45)
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(fig_dir / "figure_07_sg_param_generalization.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_07_sg_param_generalization.png", dpi=300, bbox_inches="tight")

    summary = []
    for method, group in df.groupby("method"):
        max_l2 = group[["rel_l2_phi", "rel_l2_cp", "rel_l2_cm"]].max(axis=1)
        summary.append(
            {
                "method": method,
                "mean_max_l2": max_l2.mean(),
                "max_current_error": group["relative_current_error"].max(),
                "max_flux_jump": group["max_flux_jump"].max(),
                "fit_time_s": group["fit_time_s"].iloc[0],
            }
        )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Voltage-generalization benchmark against SG finite-volume references. Surrogates are fit on integer voltages $V=-4,\ldots,4$ and tested on unseen half-step voltages $V=-3.5,-1.5,1.5,3.5$.}",
        r"\label{tab:sg_param_generalization}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & mean max rel. $L_2$ & max current err. & max flux jump & fit time (s) \\",
        r"\midrule",
    ]
    order = ["single_param", "dd_value_param", "conservative_dd_param"]
    summary = sorted(summary, key=lambda r: order.index(r["method"]))
    for r in summary:
        jump = "---" if r["method"] == "single_param" else f"{r['max_flux_jump']:.2e}"
        lines.append(
            f"{LABELS[r['method']]} & {r['mean_max_l2']:.2e} & {r['max_current_error']:.2e} & "
            f"{jump} & {r['fit_time_s']:.2e} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    for out in [table_dir / "table_sg_param_generalization.tex"]:
        out.parent.mkdir(exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
