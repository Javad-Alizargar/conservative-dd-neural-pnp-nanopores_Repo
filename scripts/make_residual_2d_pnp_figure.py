#!/usr/bin/env python3
"""Generate residual-trained 2D neural PNP benchmark figure and table."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from src.residual_pnp_2d import predict_result


LABELS = {
    "single_2d_residual": "Single",
    "dd_value_2d_residual": "DD values",
    "dd_partial_2d_residual": r"DD values + $\partial_n\phi$",
    "dd_conservative_2d_residual": "DD full",
}


def main():
    metrics_path = ROOT / "results" / "residual_2d_pnp_metrics.csv"
    models_path = ROOT / "results" / "residual_2d_pnp_models.pkl"
    fields_path = ROOT / "results" / "residual_2d_pnp_reference.json"
    if not metrics_path.exists() or not models_path.exists():
        raise SystemExit("Run run_residual_2d_pnp.py first")
    df = pd.read_csv(metrics_path)
    with models_path.open("rb") as handle:
        models = pickle.load(handle)
    states = json.loads(fields_path.read_text(encoding="utf-8"))
    ref_phi = np.asarray(states["phi"])
    x = np.linspace(0.0, 1.0, ref_phi.shape[0])
    y = np.linspace(0.0, 1.0, ref_phi.shape[1])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    cons = models["dd_conservative_2d_residual"]
    value = models["dd_value_2d_residual"]
    pred_cons = predict_result(cons, xx.ravel(), yy.ravel())[0][:, 0].reshape(xx.shape)
    pred_value = predict_result(value, xx.ravel(), yy.ravel())[0][:, 0].reshape(xx.shape)

    fig_dir = ROOT / "figures"
    table_dir = ROOT / "tables"
    fig_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(12.0, 6.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    ax5 = fig.add_subplot(gs[1, 2])

    order = list(LABELS)
    xpos = np.arange(len(order))
    ax0.bar(xpos, [float(df.loc[df.method == m, "max_rel_l2"].iloc[0]) for m in order], color=["#b2182b", "#ef8a62", "#fddbc7", "#2166ac"])
    ax0.set_yscale("log")
    ax0.set_xticks(xpos)
    ax0.set_xticklabels([LABELS[m] for m in order], rotation=25, ha="right")
    ax0.set_ylabel("max relative L2")
    ax0.set_title("Field error vs SG reference")
    ax0.grid(True, axis="y", lw=0.4, alpha=0.4)

    # A single network has no interface. Its stored zero is a placeholder.
    dd_order = [m for m in order if m != "single_2d_residual"]
    ax1.bar([order.index(m) for m in dd_order],
            [float(df.loc[df.method == m, "interface_flux_jump"].iloc[0]) for m in dd_order],
            color=["#ef8a62", "#fddbc7", "#2166ac"])
    ax1.set_xlim(ax0.get_xlim())
    ax1.text(order.index("single_2d_residual"), 0.5, "No\ninterface",
             transform=ax1.get_xaxis_transform(), ha="center", va="center",
             color="#42505f", fontsize=8.5, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax1.set_yscale("log")
    ax1.set_xticks(xpos)
    ax1.set_xticklabels([LABELS[m] for m in order], rotation=25, ha="right")
    ax1.set_ylabel("interface flux jump")
    ax1.set_title("Interface conservation")
    ax1.grid(True, axis="y", lw=0.4, alpha=0.4)

    ref_current = float(df["reference_current"].iloc[0])
    ax2.axhline(ref_current, color="#333333", lw=1.0, ls="--", label="SG reference")
    ax2.plot(xpos, [float(df.loc[df.method == m, "predicted_current"].iloc[0]) for m in order], marker="o", linestyle="none", color="#238b45", label="neural")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels([LABELS[m] for m in order], rotation=25, ha="right")
    ax2.set_ylabel("current")
    ax2.set_title("Current prediction")
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(True, axis="y", lw=0.4, alpha=0.4)

    panels = [
        (ref_phi, r"SG reference $\phi$", "viridis"),
        (pred_cons, r"Full DD prediction $\phi$", "viridis"),
        (np.abs(pred_value - ref_phi), r"Values only: $|\phi_{\rm DD}-\phi_{\rm SG}|$", "magma"),
    ]
    phi_min = min(ref_phi.min(), pred_cons.min())
    phi_max = max(ref_phi.max(), pred_cons.max())
    for ax, (z, title, cmap) in zip([ax3, ax4, ax5], panels):
        limits = {"vmin": phi_min, "vmax": phi_max} if ax is not ax5 else {"vmin": 0}
        im = ax.imshow(z.T, origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap=cmap, **limits)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.80)
    fig.savefig(fig_dir / "figure_12_residual_2d_pnp.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_12_residual_2d_pnp.png", dpi=300, bbox_inches="tight")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Residual-trained two-dimensional neural PNP benchmark against the non-manufactured SG finite-volume reference at $V=1$.}",
        r"\label{tab:residual_2d_pnp}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Method & max rel. $L_2$ & flux jump & current & time (s) & params & nfev \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{LABELS[r['method']]} & {r['max_rel_l2']:.2e} & {r['interface_flux_jump']:.2e} & "
            f"{r['predicted_current']:.2e} & {r['train_time_s']:.2e} & {int(r['parameters'])} & {int(r['nfev'])} " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    for out in [table_dir / "table_residual_2d_pnp.tex"]:
        out.parent.mkdir(exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
