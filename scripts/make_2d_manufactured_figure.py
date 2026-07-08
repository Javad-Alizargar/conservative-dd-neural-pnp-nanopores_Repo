#!/usr/bin/env python3
"""Generate compact 2D manufactured benchmark figure and table."""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from src.manufactured_2d import exact_fields, predict

LABELS = {
    "single_2d": "single 2D",
    "dd_value_2d": "DD value 2D",
    "conservative_dd_2d": "conservative DD 2D",
}


def main():
    metrics_path = ROOT / "results" / "manufactured_2d_metrics.csv"
    fits_path = ROOT / "results" / "manufactured_2d_fits.pkl"
    if not metrics_path.exists() or not fits_path.exists():
        raise SystemExit("Run run_2d_manufactured.py first")
    df = pd.read_csv(metrics_path)
    with fits_path.open("rb") as handle:
        fits = pickle.load(handle)
    fig_dir = ROOT / "figures"
    table_dir = ROOT / "tables"
    fig_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)

    gx = np.linspace(0, 1, 150)
    gy = np.linspace(0, 1, 110)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    x = xx.ravel()
    y = yy.ravel()
    exact_phi = exact_fields(x, y)[0].reshape(xx.shape)
    pred_cons = predict(fits["conservative_dd_2d"], x, y)[0][:, 0].reshape(xx.shape)
    err_value = np.abs(predict(fits["dd_value_2d"], x, y)[0][:, 0].reshape(xx.shape) - exact_phi)
    err_cons = np.abs(pred_cons - exact_phi)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.2), constrained_layout=True)
    panels = [
        (exact_phi, "exact potential", "viridis"),
        (pred_cons, "conservative DD", "viridis"),
        (err_value, "|error| value DD", "magma"),
        (err_cons, "|error| conservative DD", "magma"),
    ]
    for ax, (z, title, cmap) in zip(axes, panels):
        im = ax.imshow(z.T, origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap=cmap)
        ax.axvline(0.25, color="white", lw=0.8, ls="--")
        ax.axvline(0.75, color="white", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.78)
    fig.savefig(fig_dir / "figure_10_manufactured_2d.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_10_manufactured_2d.png", dpi=300, bbox_inches="tight")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Compact two-dimensional manufactured PNP-style benchmark on a rectangular charged-pore surrogate.}",
        r"\label{tab:manufactured_2d}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & max rel. $L_2$ & max $L_\infty$ & flux jump & fit time (s) \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{LABELS[r['method']]} & {r['max_rel_l2']:.2e} & {r['max_linf']:.2e} & "
            f"{r['max_flux_jump']:.2e} & {r['fit_time_s']:.2e} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    for out in [table_dir / "table_manufactured_2d.tex"]:
        out.parent.mkdir(exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

