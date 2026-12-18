"""Plot signed sectional currents from the broad-basis axisymmetric runs."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INK = "#182838"
MUTED = "#536879"
TEAL = "#007B78"
ORANGE = "#BA4A15"
EDGES = np.linspace(0, 1, 4)


def radius(z):
    return 0.5 - 0.15 * np.cos(np.pi * z)


def prepare(ax):
    ax.set_xlim(0, 1)
    ax.set_xticks(EDGES, ["0", "1/3", "2/3", "1"])
    ax.tick_params(direction="out", length=2.5, pad=3, color=MUTED)
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(MUTED)
    ax.grid(axis="y", color="#E1E7EB", linewidth=0.6)
    ax.set_axisbelow(True)


def geometry(ax):
    prepare(ax)
    ax.grid(False)
    ax.set_ylim(0, 0.78)
    ax.set_aspect("equal", adjustable="box", anchor="N")
    ax.set_yticks([0, 0.35, 0.65])
    ax.set_ylabel("Radius $r$", labelpad=2)
    ax.set_xlabel("Axial coordinate $z$", labelpad=3)
    ax.set_title("(a)   Pore meridian", loc="left", pad=8, weight="bold")
    for k, (a, b) in enumerate(zip(EDGES, EDGES[1:])):
        z = np.linspace(a, b, 151)
        ax.fill_between(z, 0, radius(z), color=("#D6E8F6", "#CDEAE4", "#D6E8F6")[k])
        ax.plot(z, radius(z), color=INK, lw=1.6)
        ax.text(0.5*(a+b), 0.15, str(k+1), va="center", ha="center", weight="bold")
    for x in EDGES[1:-1]:
        ax.plot([x, x], [0, radius(x)], ls=(0, (3, 2)), color=MUTED, lw=1.1)
    ax.plot([1, 1], [0, radius(1.)], color=MUTED, lw=1)
    ax.annotate("Charged wall", xy=(0.55, radius(0.55)), xytext=(0.05, 0.71),
                ha="left", va="center", fontsize=9,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))


def profiles(ax, strip, table, voltage):
    for panel in (ax, strip):
        prepare(panel)
        for x in EDGES[1:-1]:
            panel.axvline(x, ls=(0, (3, 2)), color="#86949E", lw=0.8, zorder=1)
    ax.tick_params(labelbottom=False)
    ax.set_title(("(b)   $V=+1$" if voltage == 1 else "(c)   $V=-1$"),
                 loc="left", pad=8, weight="bold")
    if voltage == 1:
        ax.set_ylim(0.84, 1.52)
        ax.set_yticks([0.9, 1.05, 1.2, 1.35, 1.5])
    else:
        ax.set_ylim(-1.52, -0.84)
        ax.set_yticks([-1.5, -1.35, -1.2, -1.05, -0.9])
    strip.set_ylim(-4.5, 4.5)
    strip.set_yticks([-4, 0, 4])
    strip.set_xlabel("Axial coordinate $z$", labelpad=3)
    for coupling, color in (("values", ORANGE), ("full", TEAL)):
        series = [row for row in table if int(row["V"]) == voltage and row["coupling"] == coupling]
        z, current, ref = (np.array([float(row[key]) for row in series])
                           for key in ("z", "neural", "reference"))
        assert len(z) == 120 and np.all(np.diff(z) > 0) and np.ptp(ref) == 0
        assert np.all((current > ax.get_ylim()[0]) & (current < ax.get_ylim()[1]))
        if coupling == "full":
            assert np.max(abs(current-ref))*1000 < 4.5
        # Keep traces disjoint across the two artificial interfaces.
        for a, b in zip(EDGES, EDGES[1:]):
            mask = (z > a) & (z < b)
            ax.plot(z[mask], current[mask], color=color, lw=2.7 if coupling == "full" else 2.0)
            if coupling == "full":
                strip.plot(z[mask], (current[mask] - ref[mask])*1000, color=color, lw=1.3)
    ax.axhline(ref[0], color=INK, ls=(0, (4, 3)), lw=1.1)
    strip.axhline(0, color=INK, lw=0.8, ls=(0, (4, 3)))


def main():
    with (ROOT / "results" / "axis_direct_profiles.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11, "axes.labelsize": 10,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(8.55, 3.38))
    gs = fig.add_gridspec(2, 3, left=0.073, right=0.99, top=0.88, bottom=0.16,
                          height_ratios=[2.05, 1], wspace=0.39, hspace=0.17)
    geo = fig.add_subplot(gs[:, 0])
    geometry(geo)
    for i, voltage in enumerate((1, -1)):
        ax = fig.add_subplot(gs[0, i+1])
        strip = fig.add_subplot(gs[1, i+1])
        profiles(ax, strip, table, voltage)
        if i == 0:
            ax.set_ylabel("Current $I(z)$", labelpad=4)
            strip.set_ylabel(r"$10^3 \Delta I$", labelpad=5)
    fig.legend([Line2D([], [], color=ORANGE, lw=2),
                Line2D([], [], color=TEAL, lw=2.7),
                Line2D([], [], color=INK, ls=(0, (4, 3)), lw=1.1)],
               ["Values only", "Full coupling", "FEM reference"],
               fontsize=9.5, frameon=False, loc="lower left",
               bbox_to_anchor=(0.084, 0.038), handlelength=2.1, borderaxespad=0)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "S6_axis_direct.pdf", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out / "S6_axis_direct.png", dpi=175, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


if __name__ == "__main__":
    main()
