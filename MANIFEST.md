# Reproducibility Package Manifest

## Included in v0.3.0

- `src/`: SG solvers, rectangular and axisymmetric residual PNP models, an independent axisymmetric finite-element reference, controlled fixed-feature approximation, a manufactured tapered-pore diagnostic, supporting surrogates, manufactured fields, and inverse utilities.
- `scripts/`: all benchmark, timing, figure/table regeneration, and release-validation entry points.
- `config/benchmark_cases.json`: evidence classification, exact seeds, geometries, center rules, residual multipliers, sample counts, optimizer limits, timing protocol, and failure thresholds.
- `tests/`: Cartesian flux signs, equilibrium, wall balance, quadrature, manufactured solutions and NumPy compatibility. Axisymmetric checks cover the reference solver, polarity, refinement, cylindrical differential operators, wall flux and integrated current.
- `results/`: compact reviewed CSV/JSON numerical outputs.
- `tables/`: CSV copies used to check the reported tables, including the three `axis_direct_*.csv` files for neural metrics, mesh refinement and current profiles.
- `README.md`, `CHANGELOG.md`, `requirements.txt`, `CITATION.cff`, `LICENSE`, `.gitignore`, and GitHub Actions CI.

## Excluded

- Manuscript, response, cover-letter, declaration, and submission-package files.
- Generated figure PDFs/PNGs and derived manuscript-table TeX files; scripts regenerate them.
- Pickled model caches, Python caches, local virtual environments, test caches, private notes, API credentials, and raw literature API responses.

## Release procedure

1. Run `python -m pytest -q` and `python scripts/validate_release.py`.
2. Confirm the clean/marked manuscript values against the committed CSV/JSON outputs.
3. Commit and tag the reviewed state as `v0.3.0`, then publish the GitHub release so the repository's active Zenodo integration creates the new archive version.
4. Synchronize the assigned version DOI in `CITATION.cff`, this manifest, the README, and the manuscript; retain the concept DOI as the version-independent link.

The version-independent concept DOI is <https://doi.org/10.5281/zenodo.21253418>. Earlier archives remain immutable.
