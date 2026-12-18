#!/usr/bin/env python3
"""Plot the tapered-axisymmetric manufactured benchmark."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.axisymmetric_pnp import exact_fields, predict


def main():
    with (ROOT / "results" / "axisymmetric_pnp_models.pkl").open("rb") as handle:
        models = pickle.load(handle)
    result = models["conservative_3"]
    z = np.linspace(0.0, 1.0, 151)
    eta = np.linspace(0.0, 1.0, 101)
    zz, ee = np.meshgrid(z, eta, indexing="ij")
    rr = result.case.radius(zz) * ee
    predicted, _ = predict(result, zz.ravel(), ee.ravel())
    predicted = predicted.reshape(zz.shape + (3,))
    exact = np.stack(exact_fields(zz, ee, result.case), axis=-1)

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.2), constrained_layout=True)
    labels = [r"$\phi$", r"$c_+$", r"$c_-$"]
    for column in range(3):
        mesh = axes[0, column].contourf(zz, rr, predicted[..., column], levels=40, cmap="viridis")
        axes[0, column].set_title(f"Conservative DD prediction: {labels[column]}")
        fig.colorbar(mesh, ax=axes[0, column], shrink=0.86)
        error = np.abs(predicted[..., column] - exact[..., column])
        mesh_error = axes[1, column].contourf(zz, rr, error, levels=40, cmap="magma")
        axes[1, column].set_title(f"Absolute error: {labels[column]}")
        fig.colorbar(mesh_error, ax=axes[1, column], shrink=0.86)
        for row in range(2):
            axes[row, column].set_xlabel("Axial coordinate, z")
            axes[row, column].set_ylabel("Radius, r")
            axes[row, column].set_ylim(0.0, result.case.radius_in + result.case.taper)
            for interface in [block.z1 for block in result.blocks[:-1]]:
                axes[row, column].axvline(interface, color="white", linewidth=0.8, linestyle="--", alpha=0.85)
    out_dir = ROOT / "figures"
    out_dir.mkdir(exist_ok=True)
    fig.savefig(out_dir / "figure_axisymmetric_pnp.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "figure_axisymmetric_pnp.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
