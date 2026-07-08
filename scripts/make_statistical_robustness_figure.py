#!/usr/bin/env python3
"""Generate repeated-seed robustness figures and manuscript table."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    "dd_pinn": "value continuity",
    "dd_value_displacement": "value + displacement",
    "dd_value_species_gradient": "value + species gradients",
    "conservative_dd_pinn": "full conservative",
    "dd_value_snapshot": "SG value snapshot",
    "conservative_dd_snapshot": "SG conservative snapshot",
}
COLORS = {
    "dd_pinn": "#b4553a",
    "dd_value_displacement": "#d99b2b",
    "dd_value_species_gradient": "#4f7fb8",
    "conservative_dd_pinn": "#25734d",
    "dd_value_snapshot": "#d99b2b",
    "conservative_dd_snapshot": "#25734d",
}


def summarize(df):
    rows = []
    for (benchmark, method), g in df.groupby(["benchmark", "method"]):
        rows.append(
            {
                "benchmark": benchmark,
                "method": method,
                "n": len(g),
                "mean_l2": g["max_rel_l2"].mean(),
                "std_l2": g["max_rel_l2"].std(ddof=1),
                "median_l2": g["max_rel_l2"].median(),
                "worst_l2": g["max_rel_l2"].max(),
                "mean_flux": g["max_flux_jump"].mean(),
                "std_flux": g["max_flux_jump"].std(ddof=1),
                "median_flux": g["max_flux_jump"].median(),
                "worst_flux": g["max_flux_jump"].max(),
                "failure_rate_flux_gt_1": (g["max_flux_jump"] > 1.0).mean(),
            }
        )
    return pd.DataFrame(rows)


def main():
    csv_path = ROOT / "results" / "statistical_robustness.csv"
    if not csv_path.exists():
        raise SystemExit("Run run_statistical_robustness.py first")
    df = pd.read_csv(csv_path)
    summary = summarize(df)
    fig_dir = ROOT / "figures"
    table_dir = ROOT / "tables"
    fig_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    summary.to_csv(table_dir / "statistical_robustness_summary.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.7), constrained_layout=True)
    for ax, benchmark, title in [
        (axes[0], "manufactured_stiff", "Manufactured stiff case"),
        (axes[1], "sg_snapshot", "SG snapshot bridge"),
    ]:
        sub = df[df["benchmark"] == benchmark]
        methods = list(sub["method"].drop_duplicates())
        data = [sub[sub["method"] == m]["max_flux_jump"].clip(lower=1e-16) for m in methods]
        bp = ax.boxplot(data, tick_labels=[LABELS[m] for m in methods], patch_artist=True, showfliers=True)
        for patch, method in zip(bp["boxes"], methods):
            patch.set_facecolor(COLORS[method])
            patch.set_alpha(0.62)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel("max interface flux jump")
        ax.grid(True, which="both", axis="y", lw=0.4, alpha=0.45)
        ax.tick_params(axis="x", rotation=25)
    fig.savefig(fig_dir / "figure_08_statistical_robustness.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_08_statistical_robustness.png", dpi=300, bbox_inches="tight")

    display = summary.copy()
    order = [
        ("manufactured_stiff", "dd_pinn"),
        ("manufactured_stiff", "dd_value_displacement"),
        ("manufactured_stiff", "dd_value_species_gradient"),
        ("manufactured_stiff", "conservative_dd_pinn"),
        ("sg_snapshot", "dd_value_snapshot"),
        ("sg_snapshot", "conservative_dd_snapshot"),
    ]
    display["order"] = display.apply(lambda r: order.index((r["benchmark"], r["method"])), axis=1)
    display = display.sort_values("order")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Repeated-seed robustness summary over 20 random-feature seeds. Failure rate is the fraction of seeds with maximum interface flux jump greater than one.}",
        r"\label{tab:statistical_robustness}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Benchmark & Method & mean max $L_2$ & median flux jump & worst flux jump & failure rate \\",
        r"\midrule",
    ]
    for _, r in display.iterrows():
        bench = "stiff MMS" if r["benchmark"] == "manufactured_stiff" else "SG snapshot"
        lines.append(
            f"{bench} & {LABELS[r['method']]} & {r['mean_l2']:.2e} & {r['median_flux']:.2e} & "
            f"{r['worst_flux']:.2e} & {r['failure_rate_flux_gt_1']:.2f} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    for out in [table_dir / "table_statistical_robustness.tex"]:
        out.parent.mkdir(exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
