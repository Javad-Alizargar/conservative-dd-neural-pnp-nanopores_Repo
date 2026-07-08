#!/usr/bin/env python3
"""Generate SG-neural snapshot figure and table."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    "single_snapshot": "single snapshot",
    "dd_value_snapshot": "DD value snapshot",
    "conservative_dd_snapshot": "conservative DD snapshot",
}
COLORS = {
    "single_snapshot": "#b4553a",
    "dd_value_snapshot": "#d99b2b",
    "conservative_dd_snapshot": "#25734d",
}


def main():
    metrics_path = ROOT / "results" / "sg_neural_snapshot_metrics.csv"
    pred_path = ROOT / "results" / "sg_neural_snapshot_predictions.json"
    if not metrics_path.exists() or not pred_path.exists():
        raise SystemExit("Run run_sg_neural_snapshot.py first")
    df = pd.read_csv(metrics_path)
    voltage = float(df["voltage"].iloc[0])
    payload = json.loads(pred_path.read_text())
    fig_dir = ROOT / "figures"
    table_dir = ROOT / "tables"
    fig_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.4), constrained_layout=True)
    ref = payload["reference"]
    axes[0].plot(ref["x"], ref["phi"], color="#111111", lw=1.8, label="SG reference")
    axes[1].plot(ref["x"], ref["cp"], color="#111111", lw=1.8, label="SG reference")
    axes[2].plot(ref["x"], ref["cm"], color="#111111", lw=1.8, label="SG reference")
    for method, pred in payload["predictions"].items():
        style = "--" if method != "conservative_dd_snapshot" else "-"
        axes[0].plot(pred["x"], pred["phi"], color=COLORS[method], lw=1.1, ls=style, label=LABELS[method])
        axes[1].plot(pred["x"], pred["cp"], color=COLORS[method], lw=1.1, ls=style)
        axes[2].plot(pred["x"], pred["cm"], color=COLORS[method], lw=1.1, ls=style)
    for ax, title, ylabel in zip(axes, ["Potential", "Cation", "Anion"], [r"$\phi$", r"$c_+$", r"$c_-$"]):
        ax.set_title(title)
        ax.set_xlabel("axial coordinate")
        ax.set_ylabel(ylabel)
        ax.grid(True, lw=0.4, alpha=0.45)
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(fig_dir / "figure_06_sg_neural_snapshot.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_06_sg_neural_snapshot.png", dpi=300, bbox_inches="tight")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Neural snapshot surrogate benchmark against the conservative SG finite-volume solution at $V={voltage:g}$.}}",
        r"\label{tab:sg_neural_snapshot}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & max rel. $L_2$ & flux jump & value jump & fit time (s) \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        max_l2 = max(r["rel_l2_phi"], r["rel_l2_cp"], r["rel_l2_cm"])
        lines.append(
            f"{LABELS[r['method']]} & {max_l2:.2e} & {r['max_flux_jump']:.2e} & "
            f"{r['max_value_jump']:.2e} & {r['fit_time_s']:.2e} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    for out in [table_dir / "table_sg_neural_snapshot.tex"]:
        out.parent.mkdir(exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
