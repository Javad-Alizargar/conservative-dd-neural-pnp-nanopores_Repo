#!/usr/bin/env python3
"""Generate the method and evidence schematic used in the revised manuscript."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]


def box(ax, x, y, width, height, text, color):
    patch = FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.018,rounding_size=0.02",
        facecolor=color, edgecolor="#263238", linewidth=1.0
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=8.4)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(11.2, 4.8), constrained_layout=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Interface-conservative neural collocation for PNP electrodiffusion", ha="center", va="top", fontsize=12, weight="bold")
    ax.text(0.5, 0.89, r"Predicted fields: $\phi, c_+, c_-$   |   No velocity, pressure, or fluid-flow solve", ha="center", va="top", fontsize=9.2, color="#37474f")

    x0, y0, w, h = 0.05, 0.57, 0.90, 0.18
    segments = [(0.18, "entrance", "#d9ecff"), (0.64, "bulk", "#edf6e9"), (0.18, "exit", "#fde7d7")]
    cursor = x0
    interfaces = []
    for fraction, label, color in segments:
        sw = w * fraction
        box(ax, cursor, y0, sw, h, label + " block\nfixed features", color)
        cursor += sw
        interfaces.append(cursor)
    for interface in interfaces[:-1]:
        ax.plot([interface, interface], [y0 - 0.035, y0 + h + 0.035], "--", color="#5e35b1", linewidth=1.4)
        ax.text(interface, y0 - 0.055, r"$[\phi]=[c_+]=[c_-]=0$" + "\n" + r"$[\varepsilon^2\phi_x]=[J_+]=[J_-]=0$", ha="center", va="top", fontsize=7.6, color="#4527a0")

    ax.add_patch(FancyArrowPatch((0.12, 0.80), (0.88, 0.80), arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color="#1565c0"))
    ax.text(0.50, 0.815, "dimensionless ionic charge-flux direction", ha="center", va="bottom", fontsize=8.4, color="#0d47a1")

    ax.text(0.5, 0.41, "Evidence hierarchy", ha="center", va="center", fontsize=10.2, weight="bold")
    box(ax, 0.05, 0.11, 0.25, 0.20, "Controlled exact-field fit\n1D manufactured solution\n(interface mechanism)", "#e8eaf6")
    box(ax, 0.375, 0.11, 0.25, 0.20, "Direct residual training\n2D non-manufactured PNP\n(SG used only for assessment)", "#e0f2f1")
    box(ax, 0.70, 0.11, 0.25, 0.20, "Scope and limits\nI–V, repeated seeds, stiffness,\naxisymmetry, scaling, and cost", "#fff3e0")
    for start, end in [((0.30, 0.21), (0.375, 0.21)), ((0.625, 0.21), (0.70, 0.21))]:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, linewidth=1.1, color="#455a64"))

    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "figure_01_method_schematic.pdf", bbox_inches="tight")
    fig.savefig(out / "figure_01_method_schematic.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
