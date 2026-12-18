# Interface-Conservative Domain-Decomposed Neural Collocation for Stiff Nanopore PNP Transport

Reproducibility package for the manuscript submitted to *Computers & Mathematics with Applications* (CAMWA).

Version 0.3.0 adds a residual-trained comparison in a charged, smoothly tapered pore at both voltage polarities. It preserves the rectangular SG wall-control-volume and quadrature corrections from v0.2.3. See [CHANGELOG.md](CHANGELOG.md).

1. **Reference-supervised fixed-feature diagnostics** isolate representation and artificial-interface effects. The default 1D runs project known fields and retain the legacy `*_pinn` identifiers for file compatibility.
2. **Direct residual-trained neural PNP solvers** use governing-equation, reservoir, wall and interface residuals. Training uses no numerical reference fields.
3. **Independent numerical references** include Scharfetter–Gummel (SG) finite volumes for rectangular domains and radius-weighted triangular finite elements (FEM) for the smoothly tapered pore.

## Environment

Python 3.10 or newer is supported. The reviewed local stack was Python 3.14.7, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, and pytest 9.2.0.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Fast structural verification

These checks use the archived results and small regression problems.

```bash
python -m pytest -q
python scripts/validate_release.py
```

The 17 tests cover SG and continuous flux directions, Boltzmann equilibrium, the log-concentration guard, wall balance and quadrature, a manufactured source check, positivity and NumPy compatibility. Axisymmetric tests cover exact cylinder solutions, charge reversal, mesh refinement, analytic derivatives at the axis, sloped-wall flux and integrated current.

The release validator parses the numerical outputs, compares paired `results/` and `tables/` CSVs and checks the 60 stiffness cases. It checks the FEM end reactions and species balances, verifies the neural and FEM error summaries against each polarity's finest-mesh current, and recomputes the broad-basis mean currents and variations from all 480 sectional samples.

## Central manuscript workflows

Generated figures are written to `figures/` and are intentionally excluded from the archive because the scripts reproduce them.

```bash
# Three-panel method schematic
python scripts/make_method_schematic.py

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

# Direct axisymmetric collocation, mesh refinement and current profiles
python scripts/run_axis_direct.py
python scripts/make_axis_direct.py

# Warmed, one-thread matched-accuracy timing (~2 min on the reviewed M1)
python scripts/run_matched_accuracy_efficiency.py

# Discrete SG assessment-grid refinement (~1 min on the reviewed M1)
python scripts/run_sg_grid_refinement.py
```

The separate 60-case, five-seed stiffness sweep took about 16 minutes on the reviewed Apple M1.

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

The voltage-parametric surrogate uses reference-derivative targets at interfaces. Its results address supervised interpolation.

## Direct axisymmetric comparison

The pore has radius `R(z) = 0.5 − 0.15 cos(πz)`, with `0 ≤ z ≤ 1`. Both end disks have unit concentrations and potential `V(0.5 − z)`. The sidewall has zero outward normal flux for each species and prescribed normal potential derivative `−0.5 sin²(πz)`. Both conditions use the physical sloped wall. The two polarities are `V = +1` and `V = −1`.

The driver sets one BLAS thread and writes matching CSVs to `results/` and `tables/`. Run the plotting script alone to reproduce the geometry and current profiles from the archived data.

- `axis_direct_mesh.csv` contains four nested FEM meshes per polarity. The mesh sizes count cells. The reference is the mean signed current from the two end reactions on the 192 × 96 mesh, with both reactions oriented along positive `z`. The two species imbalances are recorded separately.
- `axis_direct_metrics.csv` compares values-only and full coupling for two Gaussian widths at each polarity. Both variants match potential and log concentrations across three blocks. Full coupling also penalizes the axial potential derivative and both species flux jumps. The CSV includes conditioning, QR reconstruction, interface, wall, field and sectional transport diagnostics.
- `axis_direct_profiles.csv` contains 120 midpoint sections for each broad-basis run. Each neural current integrates the signed axial flux difference over a disk using 64-point Gauss–Legendre quadrature in `r/R(z)`. The dashed reference in `S6_axis_direct.pdf` is the FEM end-reaction current.

The field comparison uses radius-weighted relative L2 errors on matching nodes. Each reported current error compares a signed mean with the corresponding finest-mesh FEM current. The variation is the largest absolute departure from the mean divided by its magnitude. These measures can rank methods differently. With narrow features at negative voltage, full coupling reduces the flux jump and sectional variation while increasing the mean-current error.

## Configuration and outputs

- `config/benchmark_cases.json` records classification, geometry, seeds, centers, sample counts, residual multipliers, optimizer limits, timing protocol, and failure thresholds.
- `src/` contains the SG, direct-residual, controlled-approximation, axisymmetric, surrogate, and inverse modules.
- `results/` contains compact numerical CSV/JSON outputs.
- `tables/` mirrors the result CSVs used for manuscript checks.
- `scripts/` contains all run, plotting, timing, and release-validation entry points.
- `.github/workflows/ci.yml` runs the unit and release checks on pushes and pull requests.

Interface flux jumps are raw dimensionless maximum trace differences. For single-domain models, a zero in the interface-jump column means the diagnostic is inapplicable. Rectangular neural/SG current errors use the same 26-by-17 SG x-edge-midpoint/y-node locations and trapezoidal y weights for the charge flux `J_+ - J_-`, including half weights at both wall nodes. Coarser SG charge-flux fields are linearly mapped to those locations. This requires linear extrapolation only at the two boundary-adjacent x-edge columns.

The residual models use log concentrations. Evaluation stops if `|u_+| >= 5` or `|u_-| >= 5`. All reported runs completed without activating this guard.

## Scope

The implementation covers steady electrodiffusion without fluid velocity or pressure. “Interface-conservative” refers to penalties on artificial-interface species fluxes and the potential derivative, equivalent to displacement continuity for common constant permittivity. These penalties do not guarantee finite-volume balance around each collocation point.

The manufactured linear-taper study isolates supervised representation and subdomain scaling. Its zero coordinate-radial derivative does not enforce physical no-flux on a sloped wall. The separate cosine-taper study solves the physical wall problem directly and compares against a discrete FEM reference. It tests one geometry, one Debye ratio and two voltage polarities. It provides a numerical comparison for that case, with no experimental calibration or general convergence claim.

## Citation

The source repository is <https://github.com/Javad-Alizargar/conservative-dd-neural-pnp-nanopores_Repo>.

The [v0.3.0 archive](https://doi.org/10.5281/zenodo.25381449) contains the direct axisymmetric comparison and associated outputs. The version-independent concept DOI is <https://doi.org/10.5281/zenodo.21253418>. Cite the specific archive version used for a numerical comparison.
