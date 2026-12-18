# Changelog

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
