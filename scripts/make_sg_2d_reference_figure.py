#!/usr/bin/env python3
"""Generate non-manufactured 2D SG reference figure and table."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    csv_path = ROOT / "results" / "sg_2d_reference_iv.csv"
    fields_path = ROOT / "results" / "sg_2d_reference_fields.json"
    if not csv_path.exists() or not fields_path.exists():
        raise SystemExit("Run run_sg_2d_reference.py first")
    df = pd.read_csv(csv_path).sort_values("voltage")
    fields = json.loads(fields_path.read_text(encoding="utf-8"))
    fig_dir = ROOT / "figures"
    table_dir = ROOT / "tables"
    fig_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})

    state = fields["2.0"]
    phi = np.asarray(state["phi"])
    cp = np.asarray(state["cp"])
    rho = np.asarray(state["rho_fixed"])
    x = np.linspace(0.0, 1.0, phi.shape[0])
    y = np.linspace(0.0, 1.0, phi.shape[1])

    ratios = []
    for v in sorted(abs(v) for v in df["voltage"] if v > 0):
        ip = float(df.loc[df["voltage"] == v, "current"].iloc[0])
        im = float(df.loc[df["voltage"] == -v, "current"].iloc[0])
        ratios.append((v, abs(ip) / max(abs(im), 1e-14)))
    rv, rr = zip(*ratios)

    fig = plt.figure(figsize=(12.0, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    ax5 = fig.add_subplot(gs[1, 2])

    ax0.plot(df["voltage"], df["current"], marker="o", color="#225ea8")
    ax0.axhline(0.0, color="#333333", lw=0.7)
    ax0.axvline(0.0, color="#333333", lw=0.7)
    ax0.set_xlabel("applied voltage")
    ax0.set_ylabel("cross-section averaged current")
    ax0.set_title("2D non-manufactured I-V")
    ax0.grid(True, lw=0.4, alpha=0.45)

    ax1.plot(rv, rr, marker="s", color="#8c510a")
    ax1.axhline(1.0, color="#333333", lw=0.7, ls="--")
    ax1.set_xlabel(r"$|V|$")
    ax1.set_ylabel(r"$|I(+V)|/|I(-V)|$")
    ax1.set_title("2D rectification")
    ax1.grid(True, lw=0.4, alpha=0.45)

    ax2.semilogy(df["voltage"], df["residual_norm"], marker="^", color="#238b45", label="residual")
    ax2.semilogy(df["voltage"], df["axial_current_imbalance"], marker="v", color="#54278f", label="current imbalance")
    ax2.set_xlabel("applied voltage")
    ax2.set_title("Conservation diagnostics")
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(True, lw=0.4, alpha=0.45)

    for ax, z, title, cmap in [
        (ax3, rho, "asymmetric fixed charge", "coolwarm"),
        (ax4, phi, "potential, V=2", "viridis"),
        (ax5, cp, "cation concentration, V=2", "magma"),
    ]:
        im = ax.imshow(z.T, origin="lower", extent=[x.min(), x.max(), y.min(), y.max()], aspect="auto", cmap=cmap)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.82)

    fig.savefig(fig_dir / "figure_11_sg_2d_reference.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_11_sg_2d_reference.png", dpi=300, bbox_inches="tight")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Non-manufactured two-dimensional Scharfetter--Gummel finite-volume PNP reference benchmark for an asymmetric charged-pore surrogate.}",
        r"\label{tab:sg_2d_reference}",
        r"\begin{tabular}{rrrrrr}",
        r"\toprule",
        r"$V$ & current & inlet current & outlet current & axial imbalance & residual \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['voltage']:.1f} & {r['current']:.3e} & {r['inlet_current']:.3e} & {r['outlet_current']:.3e} & "
            f"{r['axial_current_imbalance']:.3e} & {r['residual_norm']:.3e} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    for out in [table_dir / "table_sg_2d_reference.tex"]:
        out.parent.mkdir(exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
