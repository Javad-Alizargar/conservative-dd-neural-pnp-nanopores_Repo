# Interface-Conservative Domain-Decomposed Neural Collocation for Stiff Nanopore PNP Transport

Reproducibility package for the manuscript submitted to *Computers & Mathematics with Applications* (CAMWA).

Version 0.4.1 reports solver evaluation counts for the stiffness sweep and labels the supervised timing interval explicitly. The numerical data from v0.4.0 are unchanged. This release includes comparisons of simultaneous derivative and flux matching, taper and screening sensitivity, extra FEM meshes, denser current and interface sampling, and two SG grids for assessing accuracy and solver time. See [CHANGELOG.md](CHANGELOG.md).

1. **Reference-supervised fixed-feature diagnostics** isolate representation and artificial-interface effects. The default 1D runs project known fields and retain the legacy `*_pinn` identifiers for file compatibility.
2. **Direct residual-trained neural PNP solvers** use governing-equation, reservoir, wall and interface residuals. Training uses no numerical reference fields.
3. **Independent numerical references** include Scharfetter–Gummel (SG) finite volumes for rectangular domains and radius-weighted triangular finite elements (FEM) for the smoothly tapered pore.

**Screening convention.** All legacy `debye_ratio` values are ε, the numerical parameter in −ε² Δφ = c₊ − c₋ + ρ. For unit bulk densities of a symmetric monovalent salt, λ_D/L₀ = ε/√2, where L₀ is the reference length. In a taper with dimensionless radius R(z), the local ratio to the physical radius is ε/(√2 R(z)).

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

The tests cover SG and continuous flux directions, Boltzmann equilibrium, the log-concentration guard, wall balance and quadrature, a manufactured source check, positivity and NumPy compatibility. Axisymmetric tests cover exact cylinder solutions, charge reversal, mesh refinement, analytic derivatives at the axis, sloped-wall flux and integrated current. Further tests check the joint-gradient residual, taper reflection, assessment-grid selection and timing medians.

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

# Joint gradients, geometry, screening, sampling and mesh checks
python scripts/run_axis_sensitivity.py
python scripts/make_axis_sensitivity.py

# Warmed, one-thread matched-accuracy timing (~2 min on the reviewed M1)
python scripts/run_matched_accuracy_efficiency.py

# Discrete SG assessment-grid refinement (~1 min on the reviewed M1)
python scripts/run_sg_grid_refinement.py

# Reuse the archived solver times or those from your latest timing run
python scripts/run_assessment_sensitivity.py
```

The original 60-case stiffness sweep recorded optimizer intervals without a log of the numerical thread settings. The sweep table and plot report solver evaluation counts instead. The driver sets one thread for future replays. This change leaves the separate matched-cost experiment and all archived outputs intact.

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

The field comparison uses radius-weighted relative L2 errors on matching nodes. Each reported current error compares a signed mean with the corresponding 192 × 96 FEM current. The variation is the largest absolute departure from the mean divided by its magnitude. These measures can rank methods differently. With narrow features at negative voltage, full coupling reduces the flux jump and sectional variation while increasing the mean-current error.

### Sensitivity checks

The two retained widths were compared experimentally. The additional solves use the better-performing broad width rule from the baseline. The configuration fixes all multipliers and sample counts.

- `axis_sensitivity_metrics.csv` compares three treatments on the original pore and two treatments for each additional pair (amplitude 0.20, ε 0.18) and (amplitude 0.15, ε 0.10) at both polarities. Joint gradients replace each axial species-flux jump with the jump in the corresponding concentration derivative. The potential derivative remains in the loss.
- `axis_sensitivity_refinement.csv` gives the three FEM mesh levels for each additional case. `axis_sensitivity_mesh.csv` tests the baseline through 240 × 120 cells in both diagonal orientations. Reference errors for neural predictions use 192 × 96 cells throughout.
- `axis_sensitivity_sampling.csv` retests the original eight fits with 1200 midpoint sections and 96 radial Gauss–Legendre nodes. The plotting script generates `S7_axis_sensitivity.pdf`.
- `assessment_sensitivity.csv` and `assessment_sensitivity_summary.csv` reassess the same SG candidates and neural seeds on 27 × 17 and 41 × 25 grids. The first tested grid meeting both median errors changes from 17 × 11 to 21 × 13. The ratios of 21.03 and 10.74 use the recorded median times in `matched_accuracy_efficiency.csv`. Running the timing benchmark again replaces the times with local measurements.
- `assessment_sensitivity_jumps.csv` compares the original 80 points with 2001 points including the walls. The single-domain row leaves interface diagnostics empty.

## Configuration and outputs

The legacy identifiers `debye_ratio`, `debye_ratios` and `debye_*` store the numerical screening parameter ε in −ε² Δφ = c₊ − c₋ + ρ. The symmetric monovalent scaling with each bulk concentration equal to one gives λ_D/L₀ = ε/√2. Existing input values are unchanged. The rectangular replay and sensitivity drivers set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and VECLIB_MAXIMUM_THREADS to one before numerical imports.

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

The manufactured linear-taper study isolates supervised representation and subdomain scaling. Its zero coordinate-radial derivative does not enforce physical no-flux on a sloped wall. The separate cosine-taper study solves the physical wall problem directly and compares against a discrete FEM reference. Two smooth profiles and two screening parameters are tested in three combinations at both voltage polarities. These are idealized numerical experiments with prescribed end data.

## Citation

The source repository is <https://github.com/Javad-Alizargar/conservative-dd-neural-pnp-nanopores_Repo>.

The [v0.4.1 release](https://github.com/Javad-Alizargar/conservative-dd-neural-pnp-nanopores_Repo/releases/tag/v0.4.1) contains the sensitivity studies and their processed data. The [archived v0.4.1 dataset and code](https://doi.org/10.5281/zenodo.25383026) match all 150 files at that tag. The version-independent concept DOI is <https://doi.org/10.5281/zenodo.21253418>. Cite the specific archive version used for a numerical comparison.
