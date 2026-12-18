#!/usr/bin/env python3
"""Generate interface-ablation figure and LaTeX table."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


ORDER = [
    "dd_pinn",
    "dd_value_displacement",
    "dd_value_species_gradient",
    "conservative_dd_pinn",
]
COLORS = {
    "dd_pinn": "#b4553a",
    "dd_value_displacement": "#d99b2b",
    "dd_value_species_gradient": "#4f7fb8",
    "conservative_dd_pinn": "#25734d",
}


def main():
    csv_path = ROOT / "results" / "interface_ablation_metrics.csv"
    if not csv_path.exists():
        raise SystemExit("Run run_interface_ablation.py first")
    df = pd.read_csv(csv_path)
    fig_dir = ROOT / "figures"
    table_dir = ROOT / "tables"
    fig_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4), constrained_layout=True)
    for method in ORDER:
        group = df[df["method"] == method].sort_values("debye_ratio")
        label = group["method_label"].iloc[0]
        axes[0].loglog(group["debye_ratio"], group["max_flux_jump"].clip(lower=1e-16), marker="o", color=COLORS[method], label=label)
        axes[1].loglog(group["debye_ratio"], group["max_displacement_jump"].clip(lower=1e-16), marker="s", color=COLORS[method], label=label)
        axes[2].loglog(
            group["debye_ratio"],
            group[["rel_l2_phi", "rel_l2_cp", "rel_l2_cm"]].max(axis=1),
            marker="^",
            color=COLORS[method],
            label=label,
        )
    axes[0].set_title("Species-flux leakage")
    axes[0].set_ylabel("max flux jump")
    axes[1].set_title("Electrostatic interface defect")
    axes[1].set_ylabel("max displacement jump")
    axes[2].set_title("Field accuracy")
    axes[2].set_ylabel("max relative $L_2$ error")
    ratios = sorted(df["debye_ratio"].unique())
    for ax in axes:
        ax.set_xlabel(r"Screening parameter $\varepsilon$")
        ax.set_xticks(ratios, [f"{ratio:.3f}" for ratio in ratios])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(True, which="both", lw=0.4, alpha=0.45)
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(fig_dir / "figure_04_interface_ablation.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_04_interface_ablation.png", dpi=300, bbox_inches="tight")

    focus = df[df["debye_ratio"] == df["debye_ratio"].min()].copy()
    focus["max_rel_l2"] = focus[["rel_l2_phi", "rel_l2_cp", "rel_l2_cm"]].max(axis=1)
    focus["order"] = focus["method"].map({m: i for i, m in enumerate(ORDER)})
    focus = focus.sort_values("order")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Interface-constraint ablation at the most demanding default stiffness case, $\varepsilon=0.035$.}",
        r"\label{tab:interface_ablation}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Interface treatment & max rel. $L_2$ & flux jump & disp. jump & time (s) \\",
        r"\midrule",
    ]
    for _, r in focus.iterrows():
        lines.append(
            f"{r['method_label']} & {r['max_rel_l2']:.2e} & {r['max_flux_jump']:.2e} & "
            f"{r['max_displacement_jump']:.2e} & {r['train_time_s']:.2e} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    for out in [table_dir / "table_interface_ablation.tex"]:
        out.parent.mkdir(exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

