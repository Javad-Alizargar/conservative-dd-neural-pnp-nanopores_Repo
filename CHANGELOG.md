# Changelog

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

The numerical changes are intentional and materially alter the v0.1.1 rectification, 2D residual, and stiffness results. Version 0.2.0 should be used for the CAMWA revision.
