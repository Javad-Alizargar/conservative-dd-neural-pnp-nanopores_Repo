# Interface-Conservative Domain-Decomposed Neural Collocation for Stiff Nanopore PNP Transport

Reproducibility package for the manuscript submitted to *Computers & Mathematics with Applications* (CAMWA).

The package separates three evidence classes:

1. **Reference-supervised fixed-feature diagnostics** isolate representation and artificial-interface effects. The legacy `*_pinn` identifiers in the 1D filenames are retained only for backward compatibility; those default runs are not PDE-residual PINNs.
2. **Direct residual-trained neural PNP solves** use governing-equation, reservoir, wall, and interface residuals; SG fields are reserved for assessment.
3. **Scharfetter–Gummel (SG) finite-volume references** provide locally conservative application-facing calculations.

Version 0.2.3 corrects the two-dimensional SG wall-node transport balance for half-height control volumes, uses trapezoidal wall-node weights for every two-dimensional current comparison, and regenerates all affected evidence. See [CHANGELOG.md](CHANGELOG.md).

## Environment

Python 3.10 or newer is supported. The reviewed local stack was Python 3.14.7, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, and pytest 9.2.0.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Fast structural verification

These checks do not rerun the expensive sweep:

```bash
python -m pytest -q
python scripts/validate_release.py
```

The 11 tests cover SG/continuous flux direction, Boltzmann equilibrium, the fail-fast log-concentration guard, wall-control-volume balance and quadrature, a manufactured source/residual check, positivity, and NumPy-scalar compatibility. The release validator parses all JSON/CSV outputs, checks finite values, compares paired `results/` and `tables/` CSVs, verifies the common-current and guard metadata, and verifies the 60 unique stiffness cases.

## Central manuscript workflows

Generated figures are written to `figures/` and are intentionally excluded from the archive because the scripts reproduce them.

```bash
# Controlled exact-field approximation and interface ablation
python scripts/run_benchmarks.py
python scripts/make_benchmark_figures.py
python scripts/run_interface_ablation.py
python scripts/make_interface_ablation_figure.py

# Direct non-manufactured residual-trained 2D comparison (~1–2 min)
python scripts/run_residual_2d_pnp.py
python scripts/make_residual_2d_pnp_figure.py

# Corrected SG current–voltage and 2D references
python scripts/run_sg_rectification.py
python scripts/make_sg_rectification_figure.py
python scripts/run_sg_2d_reference.py
python scripts/make_sg_2d_reference_figure.py

# Predicted-trace SG snapshot and repeated-seed checks
python scripts/run_sg_neural_snapshot.py
python scripts/make_sg_neural_snapshot_figure.py
python scripts/run_statistical_robustness.py
python scripts/make_statistical_robustness_figure.py

# Tapered-axisymmetric supervised geometry bridge and subdomain scaling
python scripts/run_axisymmetric_pnp.py
python scripts/make_axisymmetric_pnp_figure.py

# Warmed, one-thread matched-accuracy timing (~2 min on the reviewed M1)
python scripts/run_matched_accuracy_efficiency.py

# Discrete SG assessment-grid refinement (~1 min on the reviewed M1)
python scripts/run_sg_grid_refinement.py
```

The 60-case five-seed stiffness sweep is deliberately separate because it took about 16 minutes on the reviewed Apple M1:

```bash
python scripts/run_residual_stiffness_sweep.py
python scripts/make_residual_stiffness_figure.py
```

Many sweep runs reach the 35-evaluation cap. The stored field/flux diagnostics remain valid, but the package does not claim universal optimizer convergence.

## Supporting workflows

```bash
python scripts/run_reference_fd.py
python scripts/make_reference_fd_figure.py
python scripts/run_sg_param_generalization.py
python scripts/make_sg_param_generalization_figure.py
python scripts/run_inverse_charge.py
python scripts/make_inverse_charge_figure.py
python scripts/run_2d_manufactured.py
python scripts/make_2d_manufactured_figure.py
```

The voltage-parametric surrogate is reference-supervised and uses reference-derivative targets at interfaces. It is a supporting interpolation diagnostic, not direct evidence for the predicted-flux interface loss.

## Configuration and outputs

- `config/benchmark_cases.json` records classification, geometry, seeds, centers, sample counts, residual multipliers, optimizer limits, timing protocol, and failure thresholds.
- `src/` contains the SG, direct-residual, controlled-approximation, axisymmetric, surrogate, and inverse modules.
- `results/` contains compact numerical CSV/JSON outputs.
- `tables/` mirrors the result CSVs used for manuscript checks.
- `scripts/` contains all run, plotting, timing, and release-validation entry points.
- `.github/workflows/ci.yml` runs the unit and release checks on pushes and pull requests.

Interface flux jumps are raw dimensionless maximum trace differences, not normalized values. They are not applicable to single-domain models. Neural/SG current errors use the same 26-by-17 SG x-edge-midpoint/y-node locations and trapezoidal y weights for the charge flux `J_+ - J_-`, including half weights at both wall nodes. Coarser SG charge-flux fields are linearly mapped to those locations; this requires linear extrapolation only at the two boundary-adjacent x-edge columns.

The residual model uses log concentrations. A fail-fast assertion stops a run if `|u_+| >= 5` or `|u_-| >= 5`, rather than clipping concentrations while retaining derivatives of an unclipped field; every reported rerun completed without activating this guard. In machine-readable CSVs, zero interface jumps for a single-domain model are sentinels for “not applicable,” not measured interface continuity.

## Scope

The numerical implementation is restricted to steady electrodiffusion. It does not solve fluid velocity, pressure, or coupled PNP–Navier–Stokes flow. “Interface-conservative neural DD” means artificial-interface flux matching plus potential-derivative continuity (equivalent to displacement continuity for common constant permittivity), not finite-volume balance around every collocation point. The axisymmetric study is a manufactured, reference-supervised geometry-transfer diagnostic; its interface traces use the physical fixed-radius axial derivative, while its zero coordinate-radial derivative is not a physical no-flux condition on the tapered wall.

## Citation

Source repository: <https://github.com/Javad-Alizargar/conservative-dd-neural-pnp-nanopores_Repo>

The archived v0.2.3 release is <https://doi.org/10.5281/zenodo.25378897>; the version-independent concept DOI is <https://doi.org/10.5281/zenodo.21253418>.
