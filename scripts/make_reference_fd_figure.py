#!/usr/bin/env python3
"""Generate finite-difference reference convergence figure and manuscript table."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    csv_path = ROOT / "results" / "reference_fd_convergence.csv"
    if not csv_path.exists():
        raise SystemExit("Run run_reference_fd.py first")
    df = pd.read_csv(csv_path)
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})

    fig, ax = plt.subplots(figsize=(5.2, 3.7), constrained_layout=True)
    for debye, group in df.groupby("debye_ratio"):
        group = group.sort_values("h")
        ax.loglog(group["h"], group["rel_l2_phi"], marker="o", label=rf"$\lambda_D/R={debye:.3f}$")
    ax.invert_xaxis()
    ax.grid(True, which="both", lw=0.4, alpha=0.45)
    ax.set_xlabel("grid spacing $h$")
    ax.set_ylabel(r"relative $L_2$ error in $\phi$")
    ax.set_title("Finite-difference reference convergence")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(fig_dir / "figure_03_reference_fd_convergence.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_03_reference_fd_convergence.png", dpi=300, bbox_inches="tight")

    last = df.sort_values(["debye_ratio", "n"]).groupby("debye_ratio").tail(2)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Finite-difference reference convergence for the manufactured electrostatic PNP operator. The table reports the two finest grids for each stiffness case.}",
        r"\label{tab:reference_fd_convergence}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"$\lambda_D/R$ & $N$ & $h$ & rel. $L_2(\phi)$ & $L_\infty(\phi)$ & observed order \\",
        r"\midrule",
    ]
    for _, r in last.iterrows():
        order = "--" if pd.isna(r["order_l2"]) else f"{r['order_l2']:.2f}"
        lines.append(f"{r['debye_ratio']:.3f} & {int(r['n'])} & {r['h']:.2e} & {r['rel_l2_phi']:.2e} & {r['linf_phi']:.2e} & {order} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    for out in [ROOT / "tables" / "table_reference_fd_convergence.tex"]:
        out.parent.mkdir(exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

