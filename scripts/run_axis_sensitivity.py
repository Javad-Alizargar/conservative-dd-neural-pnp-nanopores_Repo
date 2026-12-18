#!/usr/bin/env python3
"""Check taper, screening, penalty, sampling and element diagonal sensitivity.

The neural fits use exactly the point counts, weights and width rules in
axis_neural. All additional cases are exploratory. FEM fields and end currents
enter only the evaluation. Run from a separate process to set thread counts
before importing numerical libraries.
"""
import csv
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import axis_fem as fem, axis_neural as nn

CASES = (("baseline", .15, .18), ("larger_taper", .20, .18), ("stronger_screening", .15, .10))
VOLTAGES = (1, -1)


def maximum_field_error(coefficients, reference, broad, taper):
    """Largest relative L2 error in phi, c+, c- with R^2 eta volume weights."""
    z, eta = [np.linspace(0, 1, n) for n in reference.shape[:2]]
    prediction = nn.evaluate(coefficients, z[:, None], eta, broad, taper=taper)[:, :, :3]
    w = nn.radius(z, taper)[:, None]**2 * eta
    w[[0, -1], :] *= .5
    w[:, [0, -1]] *= .5
    numerator = np.sum(w[:, :, None]*(prediction-reference)**2, axis=(0, 1))
    denominator = np.sum(w[:, :, None]*reference**2, axis=(0, 1))
    return float(np.max(np.sqrt(numerator / denominator)))


def dense_current(coefficients, broad, taper):
    """1,200 axial midpoints, 96 radial Gauss points, and a separate edge check."""
    g, w = np.polynomial.legendre.leggauss(96)
    eta = (g + 1) / 2
    z = (np.arange(1200) + .5) / 1200

    def sections(x):
        radius = nn.radius(x, taper)
        fields = nn.evaluate(coefficients, x[:, None], eta, broad, taper=taper)
        return (np.pi*radius**2)[:, None]*np.einsum("ijc,j->ic", fields[:, :, 3:], eta*w)

    # Limit the memory needed for basis evaluation to 20 axial sections at once.
    flows = np.vstack([sections(chunk) for chunk in np.split(z, 60)])
    current = flows[:, 0] - flows[:, 1]
    mean = current.mean()
    variation = np.abs(current/mean - 1)
    species = np.max(np.abs(flows/flows.mean(axis=0) - 1))
    # The two physical ends and the one-sided limits near the artificial faces
    # stay separate from the equally weighted midpoint mean.
    faces = np.array([0., 1/3-1e-10, 1/3+1e-10, 2/3-1e-10, 2/3+1e-10, 1.])
    edges = sections(faces)
    return dict(mean_dense=mean, variation_dense=variation.max(), z_max=z[variation.argmax()],
                species_dense=species, max_at_edges=np.max(np.abs((edges[:, 0]-edges[:, 1])/mean - 1)))


def mesh_study(voltage, taper, epsilon, baseline):
    """Return the standard 192 x 96 solution and the sensitivity summaries.

    For this cosine taper and symmetric wall data, reversing z together with V
    and taper reflects every element across the axial midpoint. This switches
    the physical triangle diagonal. Reverse the reported current sign as well.
    """
    rows = []
    sizes = (96, 192, 240) if baseline else (48, 96, 192)
    orientations = (1, -1) if baseline else (1,)
    for nz in sizes:
        for sign in orientations:
            state = fem.solve(nz, nz//2, sign*voltage, taper=sign*taper, epsilon=epsilon)
            if nz == 192 and sign == 1:
                reference = state
            row = dict(V=voltage, Nz=nz, Nr=nz//2)
            if baseline:
                row["flipped_diagonal"] = sign == -1
            else:
                row = dict(taper=taper, epsilon=epsilon, **row)
            rows.append(dict(**row, I=sign*state["current"],
                             end_gap=abs(state["inlet"]-state["outlet"]), residual=state["residual"]))
    return reference, rows


def run_case(name, taper, epsilon, voltage, outputs):
    baseline = name == "baseline"
    ref, rows = mesh_study(voltage, taper, epsilon, baseline)
    outputs["mesh" if baseline else "refinement"].extend(rows)
    for broad in ((True, False) if baseline else (True,)):
        treatments = ["values", "full"]
        if baseline and broad:
            treatments.append("joint_gradients")
        for treatment in treatments:
            coefficients, info = nn.train(voltage, broad=broad, taper=taper,
                                          epsilon=epsilon, coupling=treatment)
            if not info["success"]:
                raise RuntimeError(f"Optimizer did not terminate successfully: {name}, {voltage}, "
                                   f"broad={broad}, {treatment}")
            diag = nn.diagnostics(coefficients, broad, taper=taper, epsilon=epsilon)
            error = maximum_field_error(coefficients, ref["fields"], broad, taper)
            mean, reference = diag["current"], ref["current"]
            relative = abs(mean/reference - 1)
            if broad:
                record = dict(case=name, amplitude=taper, epsilon=epsilon, V=voltage,
                              treatment=treatment, reference=reference, success=info["success"],
                              max_field=error, mean=mean, relative_current=relative,
                              variation=diag["variation"], jump=diag["jump"], wall=diag["wall"])
                record.update(info)
                for key in ("displacement_jump", "value_jump", "potential_wall",
                            "cation_variation", "anion_variation"):
                    record[key] = diag[key]
                outputs["metrics"].append(record)
            if baseline and treatment != "joint_gradients":
                dense = dense_current(coefficients, broad, taper)
                outputs["sampling"].append(dict(
                    V=voltage, width="broad" if broad else "narrow", coupling=treatment,
                    reference=reference, current=mean, current_error=relative,
                    variation=diag["variation"], jump=diag["jump"], wall=diag["wall"],
                    max_rel_l2=error, **dense, dense_mean_error=abs(dense["mean_dense"]/reference - 1)))
            print(f"{name}, V={voltage:+}, broad={broad}, {treatment}, "
                  f"current difference={relative:.6g}", flush=True)


def main():
    outputs = {key: [] for key in ("metrics", "refinement", "mesh", "sampling")}
    for name, taper, epsilon in CASES:
        for voltage in VOLTAGES:
            run_case(name, taper, epsilon, voltage, outputs)
    for folder in (ROOT / "results", ROOT / "tables"):
        folder.mkdir(exist_ok=True)
        for key, rows in outputs.items():
            with (folder / f"axis_sensitivity_{key}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
