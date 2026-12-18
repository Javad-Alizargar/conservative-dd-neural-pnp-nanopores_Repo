"""Plot broad-basis axisymmetric sensitivity checks and the joint control."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#182838", "#536879", "#DEE6EC"
STYLE = {"values": ("#BA4A15", "o", "Values only"),
         "full": ("#007B78", "s", "Full coupling"),
         "joint_gradients": ("#65468A", "D", "Joint gradients")}


def marker(method):
    color, shape, _ = STYLE[method]
    return dict(color=color, marker=shape, markersize=6.5, markeredgewidth=1.4,
                markerfacecolor="white" if method == "values" else color, linestyle="none")


def prepare(ax, title):
    ax.set_title(title, loc="left", weight="bold", pad=9)
    for side in ("right", "left", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", color=MUTED, length=3)
    ax.grid(axis="x", color=GRID, linewidth=.7)
    ax.set_axisbelow(True)


def variation_panel(ax, rows):
    prepare(ax, "(a)   Axial current variation (%)")
    ax.set_xscale("log")
    ax.set_xlim(.09, 115)
    ax.set_xticks([.1, 1., 10., 100.], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Logarithmic scale", color=MUTED)
    ax.set_ylim(-.5, 4.65)
    ax.set_yticks([3.45, 2.5, .95, 0], ["$V=+1$", "$V=-1$"]*2)
    for shift, case, label in ((2.5, "larger_taper", "Larger taper"),
                               (0, "stronger_screening", "Stronger screening")):
        row = rows[case, 1, "full"]
        a, eps = (float(row[key]) for key in ("amplitude", "epsilon"))
        ax.text(.1, shift+1.8, f"{label}   " + rf"$a={a:.2f},\,\epsilon={eps:.2f}$",
                ha="left", va="center", fontsize=10.3, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        for v, y in ((1, shift+.95), (-1, shift)):
            points = {method: 100*float(rows[case, v, method]["variation"])
                      for method in ("full", "values")}
            ax.plot(list(points.values()), [y, y], color="#9EACB8", lw=1.1)
            for method, x in points.items():
                ax.plot(x, y, **marker(method))
                ax.annotate(f"{x:.3f}" if method == "full" else f"{x:.2f}", (x, y),
                            xytext=(0, 6), textcoords="offset points", ha="center",
                            va="bottom", color=STYLE[method][0], fontsize=9.6)


def control_panel(ax, rows, title, field, multiplier, ticks, limit, places):
    prepare(ax, title)
    ax.set_xlim(0, limit)
    ax.set_xticks(ticks)
    ax.set_ylim(-.5, 1.5)
    ax.set_yticks([1, 0], ["$V=+1$", "$V=-1$"])
    for v, y in ((1, 1), (-1, 0)):
        for method, offset in (("full", .19), ("joint_gradients", -.19)):
            x = multiplier*float(rows["baseline", v, method][field])
            color = STYLE[method][0]
            ax.hlines(y+offset, 0, x, colors=color, lw=1.4)
            ax.plot(x, y+offset, **marker(method))
            ax.annotate(f"{x:.{places}f}", (x, y+offset), xytext=(7, 0),
                        textcoords="offset points", va="center", color=color, fontsize=9.6)


def main():
    with (ROOT / "results" / "axis_sensitivity_metrics.csv").open() as stream:
        rows = {(r["case"], int(r["V"]), r["treatment"]): r for r in csv.DictReader(stream)}
    if len(rows) != 14 or any(r["success"] != "True" for r in rows.values()):
        raise ValueError("Expected all 14 successful broad-basis fits.")
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.titlesize": 11,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK})
    fig = plt.figure(figsize=(8.7, 4.45))
    grid = fig.add_gridspec(2, 2, left=.096, right=.981, top=.825, bottom=.135,
                            wspace=.36, hspace=.72)
    variation_panel(fig.add_subplot(grid[:, 0]), rows)
    control_panel(fig.add_subplot(grid[0, 1]), rows,
                  r"(b)   Peak species flux jump ($\times 10^{-4}$)",
                  "jump", 1e4, np.arange(0, 11, 2), 11, 2)
    control_panel(fig.add_subplot(grid[1, 1]), rows,
                  "(c)   Mean current difference (%)",
                  "relative_current", 100, [0, .02, .04, .06], .075, 4)
    handles = [Line2D([], [], label=STYLE[key][2], **marker(key)) for key in STYLE]
    fig.legend(handles=handles, ncol=3, loc="upper center", frameon=False,
               handletextpad=.25, columnspacing=2.1, fontsize=11)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "S7_axis_sensitivity.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "S7_axis_sensitivity.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
