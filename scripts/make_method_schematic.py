#!/usr/bin/env python3
"""Generate Figure 1 for the interface-conservative neural PNP study.

This adapts the original three-panel method schematic. Panel A shows the
rectangular residual benchmark. Its fixed charge includes near-wall layers
in the fluid rather than a prescribed surface charge on the insulating wall.
Panel B shows interface targets for a common screening parameter.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


INK = "#192739"
WALL = "#47576b"
BLUE = "#1953c8"
YELLOW = "#fff194"
GREEN = "#baf5d8"
PAPER = "#f7f9fc"
PEACH = "#ffbfaa"


def box(ax, x, y, w, h, label, fc, ec=INK, fs=11.8, lw=1.15, weight="normal"):
    patch = patches.Rectangle(
        (x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, joinstyle="round"
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fs, color=INK, weight=weight, linespacing=1.07)
    return patch


def setup(ax, title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=8, color=INK)


def draw_geometry(ax):
    setup(ax, "A. Pore decomposition")
    ax.add_patch(patches.Rectangle(
        (0.004, 0.018), 0.992, 0.967, facecolor=PAPER, edgecolor="#c6d1df", lw=1.15
    ))
    left, width = 0.044, 0.912
    x1, x2 = left + 0.33 * width, left + 0.67 * width
    for y in (0.222, 0.737):
        ax.add_patch(patches.Rectangle((left, y), width, 0.104, facecolor=WALL,
                                       edgecolor=INK, lw=1.1))
    ax.text(0.5, 0.915, "Insulating walls", ha="center", va="center",
            color=INK, weight="bold", fontsize=12.6)
    for y in (0.274, 0.789):
        ax.text(0.5, y, r"$J_{\pm,y}=0,\quad \partial_y\phi=0$",
                ha="center", va="center", color="white", fontsize=12)

    # Draw the three blocks and the distributed charge near the walls.
    for x0, x_end, color, label in (
        (left, x1, "#f9f1ba", "Entrance"),
        (x1, x2, "#cdf6e7", "Bulk"),
        (x2, left + width, "#f9f1ba", "Exit"),
    ):
        ax.add_patch(patches.Rectangle((x0, 0.326), x_end - x0, 0.411,
                                       facecolor=color, edgecolor="none"))
        ax.text((x0 + x_end) / 2, 0.443, label, ha="center", va="center",
                fontsize=12.1, color=INK, weight="bold" if label == "Bulk" else "normal")
    for y in (0.326, 0.679):
        ax.add_patch(patches.Rectangle((left, y), width, 0.058, facecolor=PEACH,
                                       edgecolor="none"))
        for x in np.linspace(left + width / 12, left + 11 * width / 12, 6):
            ax.text(x, y + 0.029, "−", color="#822f24", fontsize=13, weight="bold",
                    va="center", ha="center")
    ax.add_patch(patches.Rectangle((left, 0.326), width, 0.411, facecolor="none",
                                   edgecolor=BLUE, lw=1.1))
    # Orient each internal normal in the common positive axial direction.
    for x, label in ((x1, r"$\Gamma_{12}$"), (x2, r"$\Gamma_{23}$")):
        ax.plot([x, x], [0.326, 0.737], ls=(0, (4, 3)), color=INK, lw=1.5)
        ax.text(x, 0.165, label, ha="center", va="center", color=INK, fontsize=13)
    ax.annotate("", xy=(0.918, 0.542), xytext=(0.082, 0.542),
                arrowprops=dict(arrowstyle="->", lw=2.6, color=BLUE, mutation_scale=18))
    ax.text(0.5, 0.617, r"$I$ at $V=1$", color="#153e96", weight="bold",
            ha="center", va="center", fontsize=12.2)
    ax.text(0.5, 0.075, "Artificial interfaces", ha="center", va="center",
            color=INK, fontsize=11.8)


def draw_interface(ax):
    setup(ax, "B. Interface targets")
    for k, (x, color) in enumerate(((0.005, YELLOW), (0.385, GREEN), (0.765, YELLOW)), 1):
        box(ax, x, 0.766, 0.23, 0.218, rf"$\mathrm{{NN}}_{k}$", color, fs=16)
    for x1, x2, label in ((0.235, 0.385, r"$\Gamma_{12}$"),
                          (0.615, 0.765, r"$\Gamma_{23}$")):
        ax.annotate("", xy=(x2, 0.852), xytext=(x1, 0.852),
                    arrowprops=dict(arrowstyle="<->", lw=1.65, shrinkA=0, shrinkB=0,
                                    color=INK, mutation_scale=13))
        ax.text((x1 + x2) / 2, 0.922, label, ha="center", va="center", fontsize=11.8)
    constraints = [
        ("Ion flux", r"$[\mathbf{n}\!\cdot\!\mathbf{J}_{\pm}]=0$", "#dbeafe"),
        ("Potential\nderivative", r"$[\partial_n\phi]=0$", "#ddf8ec"),
        ("Field values", r"$[\phi]=[c_{\pm}]=0$", "#fff8c5"),
    ]
    y = 0.562
    for title, formula, color in constraints:
        box(ax, 0.005, y, 0.398, 0.14, title, color)
        ax.plot([0.403, 0.47], [y + 0.07] * 2, lw=1.45, color="#7589a4", zorder=0)
        box(ax, 0.47, y, 0.525, 0.14, formula, PAPER, fs=13.2)
        y -= 0.187
    box(ax, 0.005, 0.018, 0.99, 0.118, "Penalize jumps in predicted traces",
        "#ffe8e4", ec="#be4231", fs=11.5, weight="bold")


def draw_validation(ax):
    setup(ax, "C. Numerical tests")
    steps = [
        ("1D reference\nfit", "Field errors", "#dbeafe"),
        ("Ablation", "Flux jumps", "#fff8c5"),
        ("Rectangular\npore", "2D residual\ntest", "#ddf8ec"),
        ("Tapered\npore", "Axisymmetric\nresidual test", "#f3e7ff"),
        ("Screening\nsweep", "Failure rates", "#ffecd5"),
    ]
    for i, (left, right, color) in enumerate(steps, 1):
        y = 0.907 - 0.203 * (i - 1)
        ax.add_patch(patches.Ellipse((0.047, y), 0.086, 0.086,
                                     facecolor=INK, edgecolor="none"))
        ax.text(0.047, y, str(i), color="white", ha="center", va="center",
                fontsize=11.8, fontweight="bold")
        box(ax, 0.125, y - 0.077, 0.363, 0.154, left, color)
        ax.annotate("", xy=(0.594, y), xytext=(0.488, y),
                    arrowprops=dict(arrowstyle="->", lw=1.7, shrinkA=0, shrinkB=1,
                                    color=WALL, mutation_scale=13))
        box(ax, 0.598, y - 0.077, 0.397, 0.154, right, PAPER)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "figures",
                        help="Output directory for PDF and PNG files")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig = plt.figure(figsize=(12.5, 4.87))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.0, 1.03],
                              left=0.008, right=0.992, bottom=0.002, top=0.805, wspace=0.078)
        draw_geometry(fig.add_subplot(gs[0, 0]))
        draw_interface(fig.add_subplot(gs[0, 1]))
        draw_validation(fig.add_subplot(gs[0, 2]))
        fig.suptitle("Interface-conservative neural collocation for nanopore electrodiffusion",
                     fontsize=19.4, fontweight="bold", y=0.988, color="#101c31")
        fig.savefig(out / "figure_01_method_schematic.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "figure_01_method_schematic.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
