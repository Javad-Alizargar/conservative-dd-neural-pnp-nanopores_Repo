#!/usr/bin/env python3
"""Generate SG finite-volume rectification figure and table."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    csv_path = ROOT / "results" / "sg_rectification_iv.csv"
    fields_path = ROOT / "results" / "sg_rectification_fields.json"
    if not csv_path.exists() or not fields_path.exists():
        raise SystemExit("Run run_sg_rectification.py first")
    df = pd.read_csv(csv_path).sort_values("voltage")
    fields = json.loads(fields_path.read_text())
    fig_dir = ROOT / "figures"
    table_dir = ROOT / "tables"
    fig_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.5), constrained_layout=True)
    axes[0].plot(df["voltage"], df["current"], marker="o", color="#225ea8")
    axes[0].axhline(0.0, color="#333333", lw=0.7)
    axes[0].axvline(0.0, color="#333333", lw=0.7)
    axes[0].set_xlabel("applied voltage")
    axes[0].set_ylabel("dimensionless current")
    axes[0].set_title("Asymmetric I-V response")
    axes[0].grid(True, lw=0.4, alpha=0.45)

    ratios = []
    pos = sorted(v for v in df["voltage"] if v > 0)
    for v in pos:
        ip = float(df.loc[df["voltage"] == v, "current"].iloc[0])
        im = float(df.loc[df["voltage"] == -v, "current"].iloc[0])
        ratios.append((v, abs(ip) / max(abs(im), 1e-14)))
    rv, rr = zip(*ratios)
    axes[1].plot(rv, rr, marker="s", color="#8c510a")
    axes[1].axhline(1.0, color="#333333", lw=0.7, ls="--")
    axes[1].set_xlabel(r"$|V|$")
    axes[1].set_ylabel(r"$|I(+V)|/|I(-V)|$")
    axes[1].set_title("Rectification ratio")
    axes[1].grid(True, lw=0.4, alpha=0.45)

    x = np.linspace(0.0, 1.0, len(next(iter(fields.values()))["phi"]))
    for key, color in [("-4.0", "#b2182b"), ("4.0", "#2166ac")]:
        state = fields[key]
        axes[2].plot(x, state["phi"], color=color, lw=1.6, label=f"phi, V={key}")
    rho = np.asarray(fields["4.0"]["rho_fixed"])
    axes[2].fill_between(x, 0.18 * rho / max(abs(rho.min()), abs(rho.max())), 0, color="#999999", alpha=0.25, label="fixed charge")
    axes[2].set_xlabel("axial coordinate")
    axes[2].set_ylabel("potential / scaled charge")
    axes[2].set_title("Charged-pore asymmetry")
    axes[2].legend(frameon=False, fontsize=7)
    axes[2].grid(True, lw=0.4, alpha=0.45)

    fig.savefig(fig_dir / "figure_05_sg_rectification.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_05_sg_rectification.png", dpi=300, bbox_inches="tight")

    focus = df[df["voltage"].abs().isin([1.0, 2.0, 4.0])].copy()
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Conservative Scharfetter--Gummel finite-volume ion-current rectification benchmark for an asymmetric charged 1D nanopore surrogate.}",
        r"\label{tab:sg_rectification}",
        r"\begin{tabular}{rrrrr}",
        r"\toprule",
        r"$V$ & current & $\bar{J}_+$ & $\bar{J}_-$ & flux variation \\",
        r"\midrule",
    ]
    for _, r in focus.sort_values("voltage").iterrows():
        lines.append(f"{r['voltage']:.1f} & {r['current']:.3e} & {r['jp_mean']:.3e} & {r['jm_mean']:.3e} & {r['flux_variation']:.3e} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    for out in [table_dir / "table_sg_rectification.tex"]:
        out.parent.mkdir(exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

