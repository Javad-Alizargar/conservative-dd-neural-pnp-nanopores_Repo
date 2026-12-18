#!/usr/bin/env python3
"""Generate stiffness-sweep figure and summary table."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    "single_2d_residual": "single residual model",
    "dd_value_2d_residual": "value DD",
    "dd_conservative_2d_residual": "conservative DD",
}
METHOD_ORDER = list(LABELS)

COLORS = {
    "single_2d_residual": "#b2182b",
    "dd_value_2d_residual": "#ef8a62",
    "dd_conservative_2d_residual": "#2166ac",
}


def summarize(df):
    rows = []
    for (debye, method), g in df.groupby(["debye", "method"]):
        rows.append(
            {
                "debye": debye,
                "method": method,
                "mean_max_rel_l2": g["max_rel_l2"].mean(),
                "median_flux_jump": g["interface_flux_jump"].median(),
                "mean_current_error": g["relative_current_error"].mean(),
                "mean_time_s": g["train_time_s"].mean(),
                "mean_nfev": g["nfev"].mean(),
                "flux_failure_rate": g["flux_failure"].mean(),
                "field_failure_rate": g["field_failure"].mean(),
                "n": len(g),
            }
        )
    return pd.DataFrame(rows)


def main():
    csv_path = ROOT / "results" / "residual_stiffness_sweep.csv"
    if not csv_path.exists():
        raise SystemExit("Run run_residual_stiffness_sweep.py first")
    df = pd.read_csv(csv_path)
    summary = summarize(df)
    fig_dir = ROOT / "figures"
    table_dir = ROOT / "tables"
    fig_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    summary.to_csv(table_dir / "residual_stiffness_summary.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.0), constrained_layout=True)
    metrics = [
        ("mean_max_rel_l2", "mean max relative L2", True),
        ("median_flux_jump", "median interface flux jump", True),
        ("mean_current_error", "mean relative current error", True),
        ("mean_nfev", "mean solver evaluations (nfev)", False),
    ]
    debyes = sorted(summary["debye"].unique(), reverse=True)
    for ax, (metric, ylabel, logy) in zip(axes.ravel(), metrics):
        for method in LABELS:
            if metric == "median_flux_jump" and method == "single_2d_residual":
                continue  # The single network has no interface to measure.
            g = summary[summary["method"] == method].sort_values("debye", ascending=False)
            ax.plot(g["debye"], g[metric], marker={"single_2d_residual": "o", "dd_value_2d_residual": "x", "dd_conservative_2d_residual": "s"}[method], markerfacecolor="none", label=LABELS[method], color=COLORS[method])
        ax.set_xlabel(r"Screening parameter $\varepsilon$")
        ax.set_ylabel(ylabel)
        ax.set_xticks(debyes)
        ax.invert_xaxis()
        if logy:
            ax.set_yscale("log")
        ax.grid(True, lw=0.4, alpha=0.45)
    axes[1, 1].set_ylim(0, 38)
    axes[1, 1].set_yticks([0, 10, 20, 30, 35])
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 1].legend(frameon=False, fontsize=8, loc="center right", title="DD models only", title_fontsize=8)
    fig.savefig(fig_dir / "figure_13_residual_stiffness_sweep.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_13_residual_stiffness_sweep.png", dpi=300, bbox_inches="tight")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Residual-trained 2D neural PNP stiffness sweep on the non-manufactured charged-pore family. Values summarize five random seeds per method and screening parameter. Field failures denote maximum relative $L_2>0.2$; flux failures denote raw dimensionless interface flux jump $>1$. Mean evaluations use the solver's reported nfev, capped at 35. Single and value DD counts coincide. A dash indicates that the single domain has no interface.}",
        r"\label{tab:residual_stiffness_sweep}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"$\varepsilon$ & Method & mean max rel. $L_2$ & median flux jump & mean current err. & mean nfev & flux fail rate & field fail rate \\",
        r"\midrule",
    ]
    summary["method_rank"] = summary["method"].map({m: i for i, m in enumerate(METHOD_ORDER)})
    for _, r in summary.sort_values(["debye", "method_rank"], ascending=[False, True]).iterrows():
        jump = "---" if r["method"] == "single_2d_residual" else f"{r['median_flux_jump']:.2e}"
        flux_fail = "---" if r["method"] == "single_2d_residual" else f"{r['flux_failure_rate']:.2f}"
        lines.append(
            f"{r['debye']:.3f} & {LABELS[r['method']]} & {r['mean_max_rel_l2']:.2e} & "
            f"{jump} & {r['mean_current_error']:.2e} & "
            f"{r['mean_nfev']:.1f} & {flux_fail} & {r['field_failure_rate']:.2f} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    for out in [table_dir / "table_residual_stiffness_sweep.tex"]:
        out.parent.mkdir(exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
