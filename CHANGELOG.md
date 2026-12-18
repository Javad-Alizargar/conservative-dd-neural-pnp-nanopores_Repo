# Changelog

## 0.4.1 — 2026-12-18

- Replace stiffness timing comparisons with the solver's evaluation counts. The archived optimizer intervals lack a thread log. Pin numerical threads before imports for future replays and distinguish optimizer-only fits in the controlled benchmark plot.
- Separate the length scale L₀ from the dimensionless local taper radius. The previous inputs, numerical predictions, diagnostic tables and matched-cost measurements are unchanged.

## 0.4.0 — 2026-12-18

- Compare joint concentration and potential derivative matching with flux coupling at both polarities in the original pore.
- Add one stronger taper and one stronger screening case, three levels of reference refinement per extra case, a 240 × 120 baseline mesh and opposite-diagonal checks.
- Reassess the timed SG candidates and neural models on two reference grids. Check interface jumps at the walls and increase axial and radial sampling for the baseline taper.
- Document the numerical screening parameter and set the thread limits for rectangular replay. Add seven paired data tables, a sensitivity plot, regression tests and cross-file consistency checks.
- Remove the fixed `nfev` and `success` columns from the linearized inverse diagnostic. The direct least-squares update has no iterative optimizer status.

## 0.3.0 — 2026-12-18

- Add a steady, source-free axisymmetric PNP boundary-value problem in a smoothly tapered pore, with prescribed wall charge and zero normal species flux on the sloped surface.
- Compare values-only and full interface coupling at both voltage polarities and two Gaussian widths. Preserve the earlier supervised linear-taper study for subdomain scaling.
- Add an independent, radius-weighted triangular finite-element solver with four nested meshes for each polarity. Compare signed total current and weighted field errors against the finest mesh.
- Publish all eight neural runs, eight mesh solves and 480 broad-basis sectional currents, with regression tests and cross-file checks.
- Restore the three-panel method diagram with updated electrodiffusion conditions and add the axisymmetric geometry and current-profile plot.

## 0.2.3 — 2026-12-18

- Correct the transverse transport divergence at the two-dimensional SG wall nodes for their half-height control volumes.
- Use trapezoidal cross-section quadrature, including half weights at both wall nodes, for every two-dimensional SG and neural current comparison.
- Regenerate all SG-dependent two-dimensional reference, residual, stiffness, refinement, and matched-cost outputs.
- Add manufactured wall-divergence, weighted conservation, and wall-weight quadrature tests.
- Synchronize the executed stiffness charge center and its field-failure diagnostic in the machine-readable configuration.

## 0.2.2 — 2026-12-18

- Evaluate neural and SG currents with the same SG x-edge-midpoint/y-node arithmetic functional, documenting the boundary-column extrapolation used when coarse SG grids are mapped to a finer assessment grid.
- Regenerate the residual-2D, stiffness-sweep, and matched-accuracy outputs affected by current evaluation.
- Replace log-concentration clipping with a fail-fast guard and record that it remains inactive in every reported residual run.
- Distinguish the stronger-charge, reduced-budget stiffness family from the smoother default residual benchmark.
- Qualify the application-facing and residual-assessment 2D SG configurations separately.
- Specify that the tapered-coordinate bridge uses the physical fixed-radius axial derivative at interfaces.
- Adopt ``Interface-Conservative'' consistently in the package and manuscript title.

## 0.2.1 — 2026-12-18

- Align the manuscript title and package metadata with assessment against a practical discrete SG reference.
- Document the direct-2D potential-derivative residual exactly as implemented and distinguish it from the scaled displacement diagnostic.
- Add exact center counts, sampling distributions, initialization, Jacobian, evaluation grids, current-imbalance formula, and timing boundaries.
- Add a reproducible $27\times17$--$41\times25$ SG discrete-reference refinement check.
- State the tapered-axisymmetric bridge's sloped-wall limitation explicitly.

## 0.2.0 — 2026-12-18

- Corrected the Scharfetter--Gummel and residual-2D electromigration pairing and regenerated every affected result.
- Reclassified controlled manufactured and snapshot workflows as reference-supervised fixed-feature diagnostics; they are no longer described as PDE-residual PINN solves.
- Coupled conservative interface penalties to predicted left/right traces rather than exact derivative targets.
- Added flux-sign equilibrium tests, manufactured-operator tests, a tapered-axisymmetric geometry bridge, a 60-case residual stiffness sweep, and a matched-accuracy SG/neural timing protocol.
- Added release validation, continuous integration, explicit configuration metadata, and NumPy 2 compatibility fixes.

These numerical changes materially alter the v0.1.1 rectification, 2D residual, and stiffness results.
